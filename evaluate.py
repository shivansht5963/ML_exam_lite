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
import csv
import json
import os
import re
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from PIL import Image

from preprocess import preprocess_image

DIPLOMATIC_PROMPT = (
    "Transcribe this handwritten English exam answer verbatim. "
    "Preserve spelling errors. Wrap crossed-out words in [del]...[/del]."
)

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
) -> list[dict[str, Any]]:
    """Load (image, text, filename) samples from a local/Kaggle dir or HF Dataset."""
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
            contents=[DIPLOMATIC_PROMPT, image],
        )
        return (resp.text or "").strip()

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

    norm_text = re.sub(r"\s+", " ", extracted_text).strip().lower()
    missing_quotes = []
    for item in breakdown:
        quote = re.sub(r"\s+", " ", str(item.get("quote", ""))).strip().lower()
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


def load_hf_vlm_predictor(model_id: str, max_pixels: int = 1024 * 1024):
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

        processor = AutoProcessor.from_pretrained(model_id)
        model = AutoModelForImageTextToText.from_pretrained(
            model_id,
            dtype=torch.float16 if device == "cuda" else torch.float32,
            device_map={"": 0} if device == "cuda" else None,
        ).eval()

    def predict(image: Image.Image) -> str:
        w, h = image.size
        if w * h > max_pixels:
            scale = (max_pixels / float(w * h)) ** 0.5
            image = image.resize(
                (max(1, int(w * scale)), max(1, int(h * scale))),
                Image.Resampling.LANCZOS,
            )

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": DIPLOMATIC_PROMPT},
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
        with torch.no_grad():
            generated = model.generate(
                **inputs,
                max_new_tokens=512,
                do_sample=False,
                use_cache=True,
                repetition_penalty=1.05,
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
                    "ground_truth": c_row["ground_truth"],
                    "raw_prediction": r_row["prediction"],
                    "clean_prediction": c_row["prediction"],
                }
            )
    else:
        for row in report.get("eval", {}).get("samples", []):
            rows.append(
                {
                    "filename": row["filename"],
                    "cer": row["cer"],
                    "wer": row["wer"],
                    "ground_truth": row["ground_truth"],
                    "prediction": row["prediction"],
                }
            )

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
    """Compute dataset-level CER and WER using jiwer."""
    import jiwer

    return {
        "cer": round(float(jiwer.cer(refs, hyps)), 4),
        "wer": round(float(jiwer.wer(refs, hyps)), 4),
    }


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
    import jiwer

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
        img = (
            preprocess_image(sample["image"], remove_lines=remove_lines)
            if use_preprocess
            else sample["image"]
        )
        pred = predict_fn(img)
        gt = sample["text"].strip()
        refs.append(gt)
        hyps.append(pred)

        cer_val = round(float(jiwer.cer(gt, pred)), 4)
        wer_val = round(float(jiwer.wer(gt, pred)), 4)
        elapsed = time.perf_counter() - t0
        print(
            f"[{idx}/{total}] {sample['filename']} | CER={cer_val:.4f} | WER={wer_val:.4f} ({elapsed:.1f}s)",
            flush=True,
        )

        entry: dict[str, Any] = {
            "filename": sample["filename"],
            "ground_truth": gt,
            "prediction": pred,
            "cer": cer_val,
            "wer": wer_val,
        }
        if judge is not None and rubric is not None:
            raw_judge = judge.judge_answer(
                extracted_text=pred, ground_truth=gt, rubric=rubric
            )
            entry["judge"] = validate_judge_output(
                raw_judge, extracted_text=pred, max_marks=float(rubric["max_marks"])
            )
        per_sample.append(entry)

        if checkpoint_path is not None and checkpoint_every > 0 and idx % checkpoint_every == 0:
            partial = {"summary": compute_ocr_metrics(refs, hyps), "samples": per_sample}
            checkpoint_path.write_text(json.dumps(partial, indent=2), encoding="utf-8")

        if torch is not None and torch.cuda.is_available() and idx % 25 == 0:
            torch.cuda.empty_cache()

    summary = compute_ocr_metrics(refs, hyps)
    return {"summary": summary, "samples": per_sample}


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
    args = parser.parse_args()

    samples = load_test_samples(
        args.dataset_id,
        split=args.split,
        max_samples=args.max_samples,
        image_col=args.image_col,
        text_col=args.text_col,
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
    if args.ocr_backend == "gemini":
        gemini_ocr = GeminiClientWrapper(model_name=args.gemini_model)
        predict_fn = gemini_ocr.transcribe
    else:
        resolved_model_id = resolve_hub_repo_id(args.model_id)
        predict_fn = load_hf_vlm_predictor(resolved_model_id)

    ckpt_path = Path(args.output_json).with_suffix(".partial.json") if args.output_json else None
    report: dict[str, Any] = {}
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
