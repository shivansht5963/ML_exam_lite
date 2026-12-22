"""Evaluate VLM handwritten exam OCR (CER/WER) + Gemini AI Judge rubric grading.

Designed for full-page / paragraph handwritten datasets (e.g. GNHK, IAM_Sentences,
or your custom exam dataset) with Qwen-VL, Gemma Vision, or Gemini Flash.

Examples:
    # 1) Zero-shot Qwen3-VL-4B baseline on GNHK full-page test split
    python evaluate.py --dataset-id radhakrishnadeshpande/gnhk-pagelevel --split test --max-samples 30 --model-id unsloth/Qwen3-VL-4B-Instruct-unsloth-bnb-4bit --compare-preprocess

    # 2) Zero-shot Gemini Flash baseline + AI Judge on GNHK test pages
    python evaluate.py --dataset-id radhakrishnadeshpande/gnhk-pagelevel --split test --max-samples 30 --ocr-backend gemini --compare-preprocess --run-judge
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import unicodedata
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from PIL import Image

from ocr_utils import (
    DIPLOMATIC_PROMPT,
    HANDWRITING_OCR_PROMPT,
    compute_dual_ocr_metrics,
    compute_sample_ocr_metrics,
    resize_image_for_vlm,
)
from preprocess import preprocess_image

OFFLINE_EVAL_ONLY = True
_FORBIDDEN_LIVE_GRADING_FIELDS = frozenset(
    {"ground_truth", "human_awarded_marks", "true_transcript", "student_name"}
)
_EVIDENCE_TRANSLATION = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2013": "-",
        "\u2014": "-",
        "\u00a0": " ",
    }
)


def offline_eval_only(fn):
    """Mark offline-only evaluation helpers that must never run on live grading paths."""
    fn._offline_eval_only = True
    return fn


def _try_import_shared_validator():
    try:
        from shared import grading_validator

        return grading_validator
    except ImportError:
        return None


def normalize_for_evidence(text: str) -> str:
    """Normalize text for verbatim quote matching, delegating to shared when available."""
    shared_mod = _try_import_shared_validator()
    if shared_mod is not None:
        return shared_mod.normalize_for_evidence(text)
    normalized = unicodedata.normalize("NFKC", text).translate(_EVIDENCE_TRANSLATION).lower()
    return re.sub(r"\s+", " ", normalized).strip()


def validate_live_grading_payload(payload: Any, _visited: set[int] | None = None) -> None:
    """Guard against forbidden ground-truth/PII fields if live grading payloads are checked."""
    shared_mod = _try_import_shared_validator()
    if shared_mod is not None:
        shared_mod.assert_no_forbidden_grading_fields(payload)
        return
    if payload is None or isinstance(payload, (str, bytes, int, float, bool)):
        return
    if _visited is None:
        _visited = set()
    obj_id = id(payload)
    if obj_id in _visited:
        return
    _visited.add(obj_id)
    if isinstance(payload, Mapping):
        for key, value in payload.items():
            if str(key).strip().lower() in _FORBIDDEN_LIVE_GRADING_FIELDS:
                raise ValueError(f"Forbidden evaluation/PII field in live grading payload: {key}")
            validate_live_grading_payload(value, _visited)
    elif isinstance(payload, (list, tuple, set, frozenset)):
        for item in payload:
            validate_live_grading_payload(item, _visited)


DEFAULT_RUBRIC = {
    "question_number": "Q1",
    "question_text": "Explain the concept clearly with key scientific/technical terms.",
    "reference_answer": "Accurate explanation covering the core definition, mechanism, and example.",
    "max_marks": 5.0,
    "key_concepts": [
        {"point": "Core definition", "marks": 2.0},
        {"point": "Mechanism or process", "marks": 2.0},
        {"point": "Relevant example or application", "marks": 1.0},
    ],
    "strict_spelling": False,
}


def load_test_samples(
    dataset_id: str,
    split: str = "test",
    max_samples: int = 0,
    image_col: str = "image",
    text_col: str = "text",
    *,
    eval_all: bool = False,
    stage_b_truth: bool = False,
    test_ratio: float = 0.15,
    val_ratio: float = 0.0,
    seed: int = 42,
    strategy: str = "group_hash",
    source_filter: str | None = None,
    granularity_filter: str | None = None,
    commercial_only: bool = False,
) -> list[dict[str, Any]]:
    """Load (image, text, filename) samples from a Data Lake, local dir, or HF Dataset."""
    from data_lake.loader import is_data_lake_target, load_lake_eval_samples

    if is_data_lake_target(dataset_id):
        return load_lake_eval_samples(
            dataset_id,
            split=split,
            eval_all=eval_all,
            stage_b_truth=stage_b_truth,
            test_ratio=test_ratio,
            val_ratio=val_ratio,
            seed=seed,
            strategy=strategy,
            source_filter=source_filter,
            granularity_filter=granularity_filter,
            commercial_only=commercial_only,
            max_samples=max_samples,
        )

    local_dir = Path(dataset_id)
    samples: list[dict[str, Any]] = []

    if local_dir.exists() and local_dir.is_dir():
        rows: list[dict[str, Any]] = []
        for csv_name in ("ground_truth.csv", "metadata.csv"):
            csv_path = local_dir / csv_name
            if csv_path.exists():
                with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
                    rows = list(csv.DictReader(f))
                break
        if not rows:
            json_path = local_dir / "ground_truth.json"
            if json_path.exists():
                rows = json.loads(json_path.read_text(encoding="utf-8"))
            else:
                raise FileNotFoundError(
                    f"No ground_truth.csv, metadata.csv, or ground_truth.json in {local_dir}"
                )

        for row in rows:
            row_split = row.get("split", split)
            if "split" in row and split and row_split != split:
                continue
            rel_img = row.get(image_col) or row.get("image") or row.get("file_name")
            txt = (
                row.get(text_col)
                if text_col in row
                else row.get("text") or row.get("answer_text", "")
            )
            img_path = local_dir / rel_img
            samples.append(
                {
                    "image": Image.open(img_path).convert("RGB"),
                    "text": str(txt),
                    "filename": rel_img,
                }
            )
    else:
        from datasets import DatasetDict, load_dataset

        print(f"Loading dataset '{dataset_id}' (split='{split}')...", flush=True)
        try:
            slice_expr = f"{split}[:{max_samples}]" if max_samples > 0 else split
            ds = load_dataset(dataset_id, split=slice_expr)
        except Exception:
            ds = load_dataset(dataset_id)
            if isinstance(ds, DatasetDict):
                chosen = split if split in ds else next(iter(ds.keys()))
                ds = ds[chosen]
        for idx, row in enumerate(ds):
            if max_samples > 0 and idx >= max_samples:
                break
            raw_img = row.get(image_col) or row.get("image") or row.get("image_path")
            img = (
                raw_img.convert("RGB")
                if isinstance(raw_img, Image.Image)
                else Image.open(raw_img).convert("RGB")
            )
            txt = (
                row.get(text_col)
                if text_col in row
                else row.get("text") or row.get("answer_text", "")
            )
            samples.append(
                {
                    "image": img,
                    "text": str(txt),
                    "filename": row.get("filename", f"sample_{idx}.png"),
                }
            )

    if max_samples > 0:
        samples = samples[:max_samples]
    return samples


class GeminiClientWrapper:
    """Thin wrapper around the google-genai SDK for OCR and AI Judge calls."""

    def __init__(self, model_name: str = "gemini-2.5-flash", api_key: str | None = None):
        from google import genai

        key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not key:
            raise EnvironmentError(
                "Missing GEMINI_API_KEY (or GOOGLE_API_KEY) environment variable for Gemini."
            )
        self.client = genai.Client(api_key=key)
        self.model_name = model_name

    def transcribe(self, image: Image.Image) -> str:
        resp = self.client.models.generate_content(
            model=self.model_name,
            contents=[HANDWRITING_OCR_PROMPT, image],
        )
        return (resp.text or "").strip()

    @offline_eval_only
    def judge_answer(
        self,
        *,
        extracted_text: str,
        ground_truth: str,
        rubric: dict[str, Any],
    ) -> dict[str, Any]:
        """Grade extracted OCR text against a rubric with strict JSON output."""
        prompt = (
            "You are a strict, fair exam grading AI Judge.\n"
            "Evaluate the student's OCR-transcribed answer strictly against the rubric.\n"
            "For every awarded concept point, you MUST copy a direct verbatim quote from "
            "extracted_text (do not invent words).\n\n"
            f"Question ({rubric['question_number']}): {rubric['question_text']}\n"
            f"Reference Answer: {rubric['reference_answer']}\n"
            f"Max Marks: {rubric['max_marks']}\n"
            f"Key Concepts JSON: {json.dumps(rubric['key_concepts'])}\n\n"
            f"Student Extracted Text:\n\"\"\"{extracted_text}\"\"\"\n\n"
            f"Ground-Truth Reference Transcription (for OCR fidelity audit):\n\"\"\"{ground_truth}\"\"\"\n\n"
            "Return ONLY valid JSON with keys:\n"
            "{\n"
            '  "concept_breakdown": [{"point": str, "quote": str, "awarded_marks": float}],\n'
            '  "ai_awarded_marks": float,\n'
            '  "ai_confidence": float,  // 0.000 to 1.000\n'
            '  "ocr_semantic_match": bool,\n'
            '  "reasoning": str\n'
            "}"
        )
        resp = self.client.models.generate_content(
            model=self.model_name,
            contents=prompt,
            config={"response_mime_type": "application/json"},
        )
        raw = (resp.text or "{}").strip()
        return json.loads(raw)


def validate_judge_output(
    judge_json: dict[str, Any],
    extracted_text: str,
    max_marks: float,
) -> dict[str, Any]:
    """Deterministic anti-hallucination validator & HITL router."""
    breakdown = judge_json.get("concept_breakdown", [])
    concept_sum = round(sum(float(item.get("awarded_marks", 0.0)) for item in breakdown), 2)
    claimed = round(float(judge_json.get("ai_awarded_marks", 0.0)), 2)

    warnings: list[str] = []
    if abs(concept_sum - claimed) > 1e-2:
        warnings.append(f"Sum mismatch: concept_sum={concept_sum} != claimed={claimed}; clamped.")
        claimed = concept_sum

    if claimed < 0.0 or claimed > max_marks:
        warnings.append(f"Out of bounds marks={claimed}; clamped to [0, {max_marks}].")
        claimed = min(max(claimed, 0.0), float(max_marks))

    norm_text = normalize_for_evidence(extracted_text)
    missing_quotes = []
    for item in breakdown:
        quote = normalize_for_evidence(str(item.get("quote", "")))
        if float(item.get("awarded_marks", 0.0)) > 0 and quote and quote not in norm_text:
            missing_quotes.append(item.get("quote", ""))
    if missing_quotes:
        warnings.append(f"Non-verbatim quote(s): {missing_quotes}")

    confidence = float(judge_json.get("ai_confidence", 0.5))
    if warnings:
        confidence = min(confidence, 0.60)

    if confidence >= 0.88:
        review_status = "AUTO_APPROVED"
    elif confidence >= 0.65:
        review_status = "ESCALATE"
    else:
        review_status = "FLAGGED_FOR_TEACHER"

    return {
        "ai_awarded_marks": claimed,
        "ai_confidence": round(confidence, 3),
        "review_status": review_status,
        "ocr_semantic_match": bool(judge_json.get("ocr_semantic_match", True)),
        "concept_breakdown": breakdown,
        "reasoning": judge_json.get("reasoning", ""),
        "validator_warnings": warnings,
    }


def load_hf_vlm_predictor(model_id: str, max_pixels: int = 896 * 896):
    """Load a Qwen-VL / Gemma Vision model cleanly on a single GPU without T4 compile stalls."""
    os.environ.setdefault("UNSLOTH_COMPILE_DISABLE", "1")
    os.environ.setdefault("TORCHINDUCTOR_DISABLE", "1")
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading VLM '{model_id}' on {device}...", flush=True)

    try:
        from unsloth import FastVisionModel

        model, processor = FastVisionModel.from_pretrained(model_id, load_in_4bit=True)
        FastVisionModel.for_inference(model)
    except ImportError:
        from transformers import AutoModelForImageTextToText, AutoProcessor

        adapter_cfg_path = Path(model_id) / "adapter_config.json"
        if adapter_cfg_path.exists():
            from peft import PeftModel

            base_id = json.loads(adapter_cfg_path.read_text(encoding="utf-8"))["base_model_name_or_path"]
            processor = AutoProcessor.from_pretrained(model_id)
            base_model = AutoModelForImageTextToText.from_pretrained(
                base_id,
                dtype=torch.float16 if device == "cuda" else torch.float32,
                device_map={"": 0} if device == "cuda" else None,
            )
            model = PeftModel.from_pretrained(base_model, model_id).eval()
        else:
            processor = AutoProcessor.from_pretrained(model_id)
            model = AutoModelForImageTextToText.from_pretrained(
                model_id,
                dtype=torch.float16 if device == "cuda" else torch.float32,
                device_map={"": 0} if device == "cuda" else None,
            ).eval()

    def predict(image: Image.Image) -> str:
        image = resize_image_for_vlm(image, max_pixels=max_pixels)

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": HANDWRITING_OCR_PROMPT},
                ],
            }
        ]
        prompt_text = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = processor(
            images=[image],
            text=[prompt_text],
            add_special_tokens=False,
            return_tensors="pt",
        )
        inputs = {k: v.to(model.device) for k, v in inputs.items()}
        with torch.inference_mode():
            generated = model.generate(
                **inputs,
                max_new_tokens=512,
                do_sample=False,
                use_cache=True,
                repetition_penalty=1.08,
                no_repeat_ngram_size=8,
            )
        trimmed = generated[:, inputs["input_ids"].shape[1] :]
        return processor.batch_decode(trimmed, skip_special_tokens=True)[0].strip()

    return predict


def resolve_hub_repo_id(repo_id: str) -> str:
    """Auto-fill the logged-in HF username when given a bare name or placeholder prefix."""
    if Path(repo_id).exists():
        return repo_id
    for prefix in ("your-hf-username/", "your-team/"):
        if repo_id.startswith(prefix):
            repo_id = repo_id[len(prefix) :]
            break
    if "/" in repo_id:
        return repo_id
    from huggingface_hub import HfApi

    username = HfApi().whoami()["name"]
    return f"{username}/{repo_id}"


def upload_report_to_hub(
    report: dict[str, Any],
    results_repo: str,
    metadata: dict[str, Any],
) -> str:
    """Upload full JSON + tabular CSV evaluation results to a private HF Dataset repo."""
    from huggingface_hub import HfApi

    target_repo = resolve_hub_repo_id(results_repo)
    api = HfApi()
    api.create_repo(repo_id=target_repo, repo_type="dataset", private=True, exist_ok=True)

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    payload = {"metadata": metadata, **report}

    rows: list[dict[str, Any]] = []
    if "raw" in report and "preprocessed" in report:
        for r_row, c_row in zip(report["raw"]["samples"], report["preprocessed"]["samples"]):
            rows.append(
                {
                    "filename": c_row["filename"],
                    "raw_cer": r_row["cer"],
                    "raw_wer": r_row["wer"],
                    "clean_cer": c_row["cer"],
                    "clean_wer": c_row["wer"],
                    "clean_norm_cer": c_row.get("norm_cer", c_row["cer"]),
                    "clean_norm_wer": c_row.get("norm_wer", c_row["wer"]),
                    "ground_truth": c_row["ground_truth"],
                    "raw_prediction": r_row["prediction"],
                    "clean_prediction": c_row["prediction"],
                }
            )
    else:
        for row in report.get("eval", {}).get("samples", []):
            item = {
                "filename": row["filename"],
                "cer": row["cer"],
                "wer": row["wer"],
                "norm_cer": row.get("norm_cer", row["cer"]),
                "norm_wer": row.get("norm_wer", row["wer"]),
                "ground_truth": row["ground_truth"],
                "prediction": row["prediction"],
            }
            if row.get("sample_id"):
                item["sample_id"] = row["sample_id"]
            if row.get("source_dataset"):
                item["source_dataset"] = row["source_dataset"]
            rows.append(item)

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp = Path(tmp_dir)
        json_file = tmp / "eval_report.json"
        json_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")

        csv_file = tmp / "results.csv"
        if rows:
            with csv_file.open("w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                writer.writeheader()
                writer.writerows(rows)

        uploads = [
            (json_file, "latest_eval_report.json"),
            (json_file, f"runs/{timestamp}_eval_report.json"),
        ]
        if rows:
            uploads.extend(
                [
                    (csv_file, "results.csv"),
                    (csv_file, f"runs/{timestamp}_results.csv"),
                ]
            )
        for local_path, repo_path in uploads:
            api.upload_file(
                path_or_fileobj=str(local_path),
                path_in_repo=repo_path,
                repo_id=target_repo,
                repo_type="dataset",
            )

    url = f"https://huggingface.co/datasets/{target_repo}"
    print(f"Uploaded evaluation JSON & CSV to Hugging Face Hub -> {url}", flush=True)
    return url


def compute_ocr_metrics(refs: list[str], hyps: list[str]) -> dict[str, float]:
    """Compute corpus-level and median exact + normalized CER/WER using jiwer."""
    return compute_dual_ocr_metrics(refs, hyps)


def run_eval_pass(
    samples: list[dict[str, Any]],
    predict_fn,
    *,
    use_preprocess: bool,
    remove_lines: bool = False,
    judge: GeminiClientWrapper | None = None,
    rubric: dict[str, Any] | None = None,
    checkpoint_path: Path | None = None,
    checkpoint_every: int = 10,
) -> dict[str, Any]:
    """Run VLM OCR inference (+ optional Gemini AI Judge) over all test pages."""
    try:
        import torch
    except ImportError:
        torch = None

    refs: list[str] = []
    hyps: list[str] = []
    per_sample: list[dict[str, Any]] = []

    total = len(samples)
    mode_label = "OpenCV-cleaned" if use_preprocess else "Raw"
    print(f"\n--- Running {mode_label} pass on {total} page(s) ---", flush=True)

    for idx, sample in enumerate(samples, start=1):
        t0 = time.perf_counter()
        raw_img = sample["image"] if sample.get("image") is not None else Image.open(sample["image_path"]).convert("RGB")
        img = (
            preprocess_image(raw_img, remove_lines=remove_lines)
            if use_preprocess
            else raw_img
        )
        pred = predict_fn(img)
        gt = sample["text"].strip()
        refs.append(gt)
        hyps.append(pred)

        metrics = compute_sample_ocr_metrics(gt, pred)
        elapsed = time.perf_counter() - t0
        print(
            f"[{idx}/{total}] {sample['filename']} | CER={metrics['cer']:.4f} "
            f"(Norm={metrics['norm_cer']:.4f}) | WER={metrics['wer']:.4f} ({elapsed:.1f}s)",
            flush=True,
        )

        entry: dict[str, Any] = {
            "filename": sample["filename"],
            "ground_truth": gt,
            "prediction": pred,
            **metrics,
        }
        if sample.get("sample_id"):
            entry["sample_id"] = sample["sample_id"]
        if sample.get("source_dataset"):
            entry["source_dataset"] = sample["source_dataset"]
        sample_rubric = sample.get("rubric") or rubric
        if judge is not None and sample_rubric is not None:
            raw_judge = judge.judge_answer(
                extracted_text=pred, ground_truth=gt, rubric=sample_rubric
            )
            entry["judge"] = validate_judge_output(
                raw_judge, extracted_text=pred, max_marks=float(sample_rubric["max_marks"])
            )
        per_sample.append(entry)

        if checkpoint_path is not None and checkpoint_every > 0 and idx % checkpoint_every == 0:
            partial = {"summary": compute_ocr_metrics(refs, hyps), "samples": per_sample}
            checkpoint_path.write_text(json.dumps(partial, indent=2), encoding="utf-8")

        if torch is not None and torch.cuda.is_available() and idx % 25 == 0:
            torch.cuda.empty_cache()

    summary = compute_ocr_metrics(refs, hyps)
    return {"summary": summary, "samples": per_sample}


def _run_worker_shard(
    manifest_path: str,
    out_path: str,
    model_id: str,
    max_pixels: int,
    gpu_label: str,
) -> None:
    """Execute an evaluation shard on a single isolated GPU process (resumable JSONL)."""
    import torch

    tasks = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    out_file = Path(out_path)
    completed: dict[tuple[int, str], dict[str, Any]] = {}
    if out_file.exists():
        for line in out_file.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                prev = json.loads(line)
                completed[(int(prev["idx"]), str(prev["pass_name"]))] = prev
            except Exception:
                continue

    pending = [t for t in tasks if (int(t["idx"]), str(t["pass_name"])) not in completed]
    if not pending:
        print(f"[GPU {gpu_label}] All {len(tasks)} shard pages already completed in cache.", flush=True)
        return

    predict_fn = load_hf_vlm_predictor(model_id, max_pixels=max_pixels)

    total = len(tasks)
    done_offset = len(tasks) - len(pending)
    t_start = time.perf_counter()
    with out_file.open("a", encoding="utf-8") as out_f:
        for step_idx, task in enumerate(pending, start=1):
            pos = done_offset + step_idx
            t0 = time.perf_counter()
            with Image.open(task["image_path"]) as im:
                img = im.convert("RGB")
            pred = predict_fn(img)
            gt = task["text"].strip()
            metrics = compute_sample_ocr_metrics(gt, pred)
            elapsed = time.perf_counter() - t0
            avg_sec = (time.perf_counter() - t_start) / step_idx
            eta_min = ((len(pending) - step_idx) * avg_sec) / 60.0
            print(
                f"[GPU {gpu_label} | {pos}/{total}] ({task['pass_name']}) {task['filename']} "
                f"| CER={metrics['cer']:.4f} (Norm={metrics['norm_cer']:.4f}) "
                f"| WER={metrics['wer']:.4f} ({elapsed:.1f}s, ETA={eta_min:.1f}m)",
                flush=True,
            )
            rec = {
                "idx": task["idx"],
                "pass_name": task["pass_name"],
                "filename": task["filename"],
                "sample_id": task.get("sample_id", ""),
                "source_dataset": task.get("source_dataset", ""),
                "ground_truth": gt,
                "prediction": pred,
                **metrics,
            }
            out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if step_idx % 10 == 0 or step_idx == len(pending):
                out_f.flush()
            if torch.cuda.is_available() and step_idx % 25 == 0:
                torch.cuda.empty_cache()


def _prepare_task_image(
    idx: int,
    sample: dict[str, Any],
    out_dir: Path,
    *,
    include_raw: bool,
    include_clean: bool,
    remove_lines: bool,
) -> list[dict[str, Any]]:
    """Save raw/preprocessed images to temp fast-PNGs (CPU-parallelizable)."""
    created: list[dict[str, Any]] = []
    existing_path = sample.get("image_path")
    raw_img = sample["image"] if sample.get("image") is not None else None

    if include_raw:
        if existing_path and Path(existing_path).exists():
            raw_path = Path(existing_path)
        else:
            if raw_img is None:
                raw_img = Image.open(existing_path).convert("RGB")
            raw_path = out_dir / f"raw_{idx}.png"
            raw_img.save(raw_path, format="PNG", compress_level=1)
        created.append(
            {
                "idx": idx,
                "pass_name": "raw",
                "image_path": str(raw_path),
                "text": sample["text"],
                "filename": sample["filename"],
                "sample_id": sample.get("sample_id", ""),
                "source_dataset": sample.get("source_dataset", ""),
            }
        )
    if include_clean:
        if raw_img is None:
            with Image.open(existing_path) as im:
                raw_img = im.convert("RGB")
        clean_img = preprocess_image(raw_img, remove_lines=remove_lines)
        clean_path = out_dir / f"clean_{idx}.png"
        clean_img.save(clean_path, format="PNG", compress_level=1)
        created.append(
            {
                "idx": idx,
                "pass_name": "preprocessed",
                "image_path": str(clean_path),
                "text": sample["text"],
                "filename": sample["filename"],
                "sample_id": sample.get("sample_id", ""),
                "source_dataset": sample.get("source_dataset", ""),
            }
        )
    return created


def run_parallel_hf_eval(
    samples: list[dict[str, Any]],
    *,
    model_id: str,
    num_gpus: int,
    max_pixels: int,
    include_raw: bool,
    include_clean: bool,
    remove_lines: bool,
    judge: GeminiClientWrapper | None = None,
    rubric: dict[str, Any] | None = None,
    cache_dir: Path | None = None,
) -> dict[str, dict[str, Any]]:
    """Run multi-GPU data-parallel OCR inference across all available GPUs."""
    import shutil

    use_persistent_cache = cache_dir is not None
    if use_persistent_cache:
        work_dir = Path(cache_dir)
        meta_file = work_dir / "eval_meta.json"
        expected_meta = {
            "model_id": model_id,
            "max_pixels": max_pixels,
            "num_samples": len(samples),
            "num_gpus": num_gpus,
            "include_raw": include_raw,
            "include_clean": include_clean,
            "remove_lines": remove_lines,
        }
        if meta_file.exists():
            try:
                if json.loads(meta_file.read_text(encoding="utf-8")) != expected_meta:
                    shutil.rmtree(work_dir, ignore_errors=True)
            except Exception:
                shutil.rmtree(work_dir, ignore_errors=True)
        work_dir.mkdir(parents=True, exist_ok=True)
        meta_file.write_text(json.dumps(expected_meta, indent=2), encoding="utf-8")
        tmp_ctx = None
    else:
        tmp_ctx = tempfile.TemporaryDirectory()
        work_dir = Path(tmp_ctx.name)

    try:
        tmp = work_dir
        img_dir = tmp / "images"
        img_dir.mkdir(parents=True, exist_ok=True)

        import cv2

        cv2.setNumThreads(1)
        max_workers = max(1, os.cpu_count() or 4)
        print(
            f"Preparing {len(samples)} page(s) with OpenCV across {max_workers} CPU worker(s) for {num_gpus} GPUs...",
            flush=True,
        )
        all_tasks: list[dict[str, Any]] = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = [
                pool.submit(
                    _prepare_task_image,
                    idx,
                    s,
                    img_dir,
                    include_raw=include_raw,
                    include_clean=include_clean,
                    remove_lines=remove_lines,
                )
                for idx, s in enumerate(samples)
            ]
            for fut in futures:
                all_tasks.extend(fut.result())

        procs: list[tuple[int, subprocess.Popen, Path]] = []
        for gpu_id in range(num_gpus):
            shard = all_tasks[gpu_id::num_gpus]
            if not shard:
                continue
            manifest = tmp / f"manifest_{gpu_id}.json"
            out_file = tmp / f"out_{gpu_id}.jsonl"
            manifest.write_text(json.dumps(shard), encoding="utf-8")

            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
            env["UNSLOTH_COMPILE_DISABLE"] = "1"
            env["TORCHINDUCTOR_DISABLE"] = "1"
            cmd = [
                sys.executable,
                str(Path(__file__).resolve()),
                "--_worker-manifest",
                str(manifest),
                "--_worker-out",
                str(out_file),
                "--_worker-gpu-label",
                str(gpu_id),
                "--model-id",
                model_id,
                "--max-pixels",
                str(max_pixels),
            ]
            proc = subprocess.Popen(cmd, env=env)
            procs.append((gpu_id, proc, out_file))

        merged: list[dict[str, Any]] = []
        for gpu_id, proc, out_file in procs:
            rc = proc.wait()
            if rc != 0:
                raise RuntimeError(f"GPU {gpu_id} worker failed with exit code {rc}")
            for line in out_file.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    merged.append(json.loads(line))
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()

    if use_persistent_cache:
        shutil.rmtree(work_dir, ignore_errors=True)

    by_pass: dict[str, list[dict[str, Any]]] = {}
    for item in merged:
        by_pass.setdefault(item["pass_name"], []).append(item)

    output: dict[str, dict[str, Any]] = {}
    for pass_name, items in by_pass.items():
        items.sort(key=lambda r: r["idx"])
        refs = [r["ground_truth"] for r in items]
        hyps = [r["prediction"] for r in items]
        clean_rows: list[dict[str, Any]] = []
        for r in items:
            row: dict[str, Any] = {
                "filename": r["filename"],
                "ground_truth": r["ground_truth"],
                "prediction": r["prediction"],
                "cer": r["cer"],
                "wer": r["wer"],
                "norm_cer": r.get("norm_cer", r["cer"]),
                "norm_wer": r.get("norm_wer", r["wer"]),
            }
            if r.get("sample_id"):
                row["sample_id"] = r["sample_id"]
            if r.get("source_dataset"):
                row["source_dataset"] = r["source_dataset"]
            sample_rubric = samples[r["idx"]].get("rubric") if r["idx"] < len(samples) else None
            chosen_rubric = sample_rubric or rubric
            if judge is not None and chosen_rubric is not None and pass_name != "raw":
                raw_judge = judge.judge_answer(
                    extracted_text=row["prediction"],
                    ground_truth=row["ground_truth"],
                    rubric=chosen_rubric,
                )
                row["judge"] = validate_judge_output(
                    raw_judge,
                    extracted_text=row["prediction"],
                    max_marks=float(chosen_rubric["max_marks"]),
                )
            clean_rows.append(row)
        output[pass_name] = {"summary": compute_ocr_metrics(refs, hyps), "samples": clean_rows}
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Qwen/Gemma VLM OCR + Gemini AI Judge.")
    parser.add_argument(
        "--dataset-id",
        default=os.environ.get("EXAM_DATASET_ID", "radhakrishnadeshpande/gnhk-pagelevel"),
        help="HF Dataset ID or local/Kaggle folder path.",
    )
    parser.add_argument("--split", default="test", help="Dataset split to evaluate.")
    parser.add_argument("--image-col", default="image", help="Image column name.")
    parser.add_argument("--text-col", default="text", help="Ground truth text column name.")
    parser.add_argument("--max-samples", type=int, default=0, help="Limit samples (0 = all).")
    parser.add_argument(
        "--eval-all",
        action="store_true",
        help="Stage A: evaluate across ALL unsplit Data Lake samples before fine-tuning.",
    )
    parser.add_argument(
        "--stage-b-truth",
        action="store_true",
        help="Stage B: evaluate against isolated grading/grading_truth.parquet.",
    )
    parser.add_argument("--test-ratio", type=float, default=0.15, help="Code-level test ratio for Data Lake.")
    parser.add_argument("--split-seed", type=int, default=42, help="Deterministic seed matching train.py.")
    parser.add_argument(
        "--split-strategy",
        choices=["group_hash", "stratified_source", "upstream"],
        default="group_hash",
        help="Code-level split strategy for Data Lake.",
    )
    parser.add_argument("--source-filter", default=None, help="Filter Data Lake to one source_dataset.")
    parser.add_argument("--granularity", default=None, help="Filter Data Lake granularity.")
    parser.add_argument("--commercial-only", action="store_true", help="Filter Data Lake to commercial_ok=True rows.")
    parser.add_argument(
        "--ocr-backend",
        choices=["hf", "gemini"],
        default="hf",
        help="Use Hugging Face VLM ('hf') or zero-shot Gemini ('gemini').",
    )
    parser.add_argument(
        "--model-id",
        default=os.environ.get(
            "EXAM_HUB_MODEL_ID", "unsloth/Qwen3-VL-4B-Instruct-unsloth-bnb-4bit"
        ),
        help="Hugging Face VLM repo ID (base or fine-tuned) or local checkpoint path.",
    )
    parser.add_argument(
        "--gemini-model", default="gemini-2.5-flash", help="Gemini model for OCR/Judge."
    )
    parser.add_argument("--preprocess", action="store_true", help="Apply OpenCV preprocessing.")
    parser.add_argument(
        "--remove-lines",
        action="store_true",
        help="Also attenuate notebook ruled lines during OpenCV preprocessing.",
    )
    parser.add_argument(
        "--compare-preprocess",
        action="store_true",
        help="Run both Raw and OpenCV-cleaned passes and report CER reduction.",
    )
    parser.add_argument("--run-judge", action="store_true", help="Run Gemini AI Judge rubric check.")
    parser.add_argument("--rubric", default=None, help="Path to rubric JSON file.")
    parser.add_argument("--output-json", default=None, help="Optional path to save full JSON report.")
    parser.add_argument(
        "--results-repo",
        default=os.environ.get("EXAM_RESULTS_REPO", None),
        help="Optional HF Dataset repo ID to store eval JSON + CSV (e.g. 'exam-ocr-results').",
    )
    parser.add_argument(
        "--checkpoint-every",
        type=int,
        default=10,
        help="Save partial checkpoint every N pages when --output-json is set.",
    )
    parser.add_argument(
        "--num-gpus",
        type=int,
        default=0,
        help="Number of GPUs for data-parallel eval (0 = auto-use all available GPUs).",
    )
    parser.add_argument(
        "--max-pixels",
        type=int,
        default=896 * 896,
        help="Max image pixel budget per page for VLM speed/memory (default: 896*896).",
    )
    parser.add_argument("--_worker-manifest", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--_worker-out", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--_worker-gpu-label", default="0", help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args._worker_manifest:
        _run_worker_shard(
            args._worker_manifest,
            args._worker_out,
            resolve_hub_repo_id(args.model_id),
            args.max_pixels,
            args._worker_gpu_label,
        )
        return

    samples = load_test_samples(
        args.dataset_id,
        split=args.split,
        max_samples=args.max_samples,
        image_col=args.image_col,
        text_col=args.text_col,
        eval_all=args.eval_all,
        stage_b_truth=args.stage_b_truth,
        test_ratio=args.test_ratio,
        seed=args.split_seed,
        strategy=args.split_strategy,
        source_filter=args.source_filter,
        granularity_filter=args.granularity,
        commercial_only=args.commercial_only,
    )
    if not samples:
        raise ValueError("No test samples found to evaluate.")

    rubric = (
        json.loads(Path(args.rubric).read_text(encoding="utf-8"))
        if args.rubric
        else DEFAULT_RUBRIC
    )

    judge = GeminiClientWrapper(model_name=args.gemini_model) if args.run_judge else None
    resolved_model_id = args.gemini_model
    available_gpus = 0
    if args.ocr_backend == "hf":
        import torch

        resolved_model_id = resolve_hub_repo_id(args.model_id)
        detected_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
        available_gpus = min(detected_gpus, args.num_gpus) if args.num_gpus > 0 else detected_gpus

    ckpt_path = Path(args.output_json).with_suffix(".partial.json") if args.output_json else None
    report: dict[str, Any] = {}

    if args.ocr_backend == "hf" and available_gpus > 1 and len(samples) > 1:
        # Warm cache once on parent before spawning workers so workers don't race downloads.
        from huggingface_hub import snapshot_download

        if not Path(resolved_model_id).exists():
            snapshot_download(resolved_model_id)
        else:
            adapter_cfg = Path(resolved_model_id) / "adapter_config.json"
            if adapter_cfg.exists():
                base_id = json.loads(adapter_cfg.read_text(encoding="utf-8")).get("base_model_name_or_path")
                if base_id and not Path(base_id).exists():
                    snapshot_download(base_id)

        eval_cache_dir = Path(args.output_json).with_suffix(".eval_cache") if args.output_json else None
        pass_results = run_parallel_hf_eval(
            samples,
            model_id=resolved_model_id,
            num_gpus=available_gpus,
            max_pixels=args.max_pixels,
            include_raw=args.compare_preprocess or not args.preprocess,
            include_clean=args.compare_preprocess or args.preprocess,
            remove_lines=args.remove_lines,
            judge=judge,
            rubric=rubric,
            cache_dir=eval_cache_dir,
        )
        if args.compare_preprocess:
            raw_res = pass_results["raw"]
            clean_res = pass_results["preprocessed"]
            cer_delta = round(raw_res["summary"]["cer"] - clean_res["summary"]["cer"], 4)
            report = {"raw": raw_res, "preprocessed": clean_res, "cer_improvement": cer_delta}
            print(f"Raw CER:          {raw_res['summary']['cer']:.4f} (WER: {raw_res['summary']['wer']:.4f})")
            print(
                f"Preprocessed CER: {clean_res['summary']['cer']:.4f} "
                f"(WER: {clean_res['summary']['wer']:.4f}) | Delta: {cer_delta:+.4f}"
            )
        else:
            key = "preprocessed" if args.preprocess else "raw"
            res = pass_results[key]
            report = {"eval": res}
            print(
                f"CER: {res['summary']['cer']:.4f} | WER: {res['summary']['wer']:.4f} "
                f"(n={len(samples)}, gpus={available_gpus}, preprocess={args.preprocess})"
            )
    else:
        if args.ocr_backend == "gemini":
            gemini_ocr = GeminiClientWrapper(model_name=args.gemini_model)
            predict_fn = gemini_ocr.transcribe
        else:
            predict_fn = load_hf_vlm_predictor(resolved_model_id, max_pixels=args.max_pixels)

        if args.compare_preprocess:
            raw_res = run_eval_pass(
                samples,
                predict_fn,
                use_preprocess=False,
                checkpoint_path=ckpt_path,
                checkpoint_every=args.checkpoint_every,
            )
            clean_res = run_eval_pass(
                samples,
                predict_fn,
                use_preprocess=True,
                remove_lines=args.remove_lines,
                judge=judge,
                rubric=rubric,
                checkpoint_path=ckpt_path,
                checkpoint_every=args.checkpoint_every,
            )
            cer_delta = round(raw_res["summary"]["cer"] - clean_res["summary"]["cer"], 4)
            report = {
                "raw": raw_res,
                "preprocessed": clean_res,
                "cer_improvement": cer_delta,
            }
            print(f"Raw CER:          {raw_res['summary']['cer']:.4f} (WER: {raw_res['summary']['wer']:.4f})")
            print(
                f"Preprocessed CER: {clean_res['summary']['cer']:.4f} "
                f"(WER: {clean_res['summary']['wer']:.4f}) | Delta: {cer_delta:+.4f}"
            )
        else:
            res = run_eval_pass(
                samples,
                predict_fn,
                use_preprocess=args.preprocess,
                remove_lines=args.remove_lines,
                judge=judge,
                rubric=rubric,
                checkpoint_path=ckpt_path,
                checkpoint_every=args.checkpoint_every,
            )
            report = {"eval": res}
            print(
                f"CER: {res['summary']['cer']:.4f} | WER: {res['summary']['wer']:.4f} "
                f"(n={len(samples)}, preprocess={args.preprocess})"
            )

    if ckpt_path is not None and ckpt_path.exists():
        ckpt_path.unlink()

    from data_lake.loader import compute_per_source_breakdown

    for block_key in ("eval", "preprocessed", "raw"):
        if block_key in report and isinstance(report[block_key], dict):
            breakdown = compute_per_source_breakdown(report[block_key].get("samples") or [])
            if breakdown:
                report[block_key]["source_breakdown"] = breakdown
                print(f"\nPer-source breakdown ({block_key}):")
                for src, stats in breakdown.items():
                    print(
                        f"  - {src}: n={stats['num_samples']} | "
                        f"mean_cer={stats['mean_cer']:.4f} | mean_wer={stats['mean_wer']:.4f}"
                    )

    if args.output_json:
        Path(args.output_json).write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Saved evaluation report -> {args.output_json}")

    if args.results_repo:
        upload_report_to_hub(
            report,
            args.results_repo,
            metadata={
                "dataset_id": args.dataset_id,
                "split": args.split,
                "model_id": resolved_model_id,
                "ocr_backend": args.ocr_backend,
                "num_samples": len(samples),
                "compare_preprocess": args.compare_preprocess,
                "preprocess": args.preprocess,
            },
        )


if __name__ == "__main__":
    main()
