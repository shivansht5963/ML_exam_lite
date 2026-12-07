"""Evaluate handwritten exam OCR models (CER/WER) + Gemini AI Judge rubric grading.

Supports:
  1. Zero-shot Gemini VLM baseline or fine-tuned Hugging Face model (VLM / TrOCR).
  2. Side-by-side Raw vs. OpenCV-preprocessed CER/WER comparison (--compare-preprocess).
  3. Gemini AI Judge with strict JSON schema, verbatim quote checks, and
     confidence-gated routing (AUTO_APPROVED / ESCALATE / FLAGGED_FOR_TEACHER).

Examples:
    # Measure zero-shot Gemini baseline on local 30-page Truth Set
    python evaluate.py --dataset-id ./truth_set --ocr-backend gemini --compare-preprocess

    # Evaluate your fine-tuned HF Hub model + Gemini AI Judge
    python evaluate.py --dataset-id your-team/exam-ocr-data --model-id your-team/exam-ocr-v0 --rubric rubric.json
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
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
    """Load (image, text, filename) samples from a local directory or HF Dataset."""
    local_dir = Path(dataset_id)
    samples: list[dict[str, Any]] = []

    if local_dir.exists() and local_dir.is_dir():
        csv_path = local_dir / "ground_truth.csv"
        json_path = local_dir / "ground_truth.json"
        if csv_path.exists():
            with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
                rows = list(csv.DictReader(f))
        elif json_path.exists():
            rows = json.loads(json_path.read_text(encoding="utf-8"))
        else:
            raise FileNotFoundError(f"No ground_truth.csv or ground_truth.json in {local_dir}")

        for row in rows:
            row_split = row.get("split", split)
            if "split" in row and split and row_split != split:
                continue
            rel_img = row.get(image_col) or row.get("image") or row.get("file_name")
            txt = row.get(text_col) if text_col in row else row.get("text") or row.get("answer_text", "")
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

        ds = load_dataset(dataset_id)
        if isinstance(ds, DatasetDict):
            chosen = split if split in ds else next(iter(ds.keys()))
            ds = ds[chosen]
        for idx, row in enumerate(ds):
            if max_samples > 0 and idx >= max_samples:
                break
            raw_img = row.get(image_col) or row.get("image") or row.get("image_path")
            img = raw_img.convert("RGB") if isinstance(raw_img, Image.Image) else Image.open(raw_img).convert("RGB")
            txt = row.get(text_col) if text_col in row else row.get("text") or row.get("answer_text", "")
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
    """Deterministic anti-hallucination validator & HITL router (PDF Section 3 & 4)."""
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


def load_hf_ocr_predictor(model_id: str, track: str = "vlm"):
    """Load a fine-tuned HF Hub model (VLM or TrOCR) via from_pretrained()."""
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"

    if track == "trocr":
        from transformers import TrOCRProcessor, VisionEncoderDecoderModel

        processor = TrOCRProcessor.from_pretrained(model_id)
        model = VisionEncoderDecoderModel.from_pretrained(model_id).to(device).eval()

        def predict(image: Image.Image) -> str:
            pixel_values = processor(images=image, return_tensors="pt").pixel_values.to(device)
            with torch.no_grad():
                ids = model.generate(pixel_values, max_new_tokens=128)
            return processor.batch_decode(ids, skip_special_tokens=True)[0].strip()

        return predict

    from transformers import AutoModelForImageTextToText, AutoProcessor

    processor = AutoProcessor.from_pretrained(model_id)
    model = AutoModelForImageTextToText.from_pretrained(
        model_id,
        torch_dtype=torch.float16 if device == "cuda" else torch.float32,
        device_map="auto" if device == "cuda" else None,
    ).eval()

    def predict(image: Image.Image) -> str:
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": DIPLOMATIC_PROMPT},
                ],
            }
        ]
        prompt_text = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = processor(text=[prompt_text], images=[image], return_tensors="pt", padding=True)
        inputs = {k: v.to(model.device) for k, v in inputs.items()}
        with torch.no_grad():
            generated = model.generate(**inputs, max_new_tokens=512, do_sample=False)
        trimmed = generated[:, inputs["input_ids"].shape[1] :]
        return processor.batch_decode(trimmed, skip_special_tokens=True)[0].strip()

    return predict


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
    judge: GeminiClientWrapper | None = None,
    rubric: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run OCR inference (+ optional Gemini AI Judge) over all test samples."""
    import jiwer

    refs: list[str] = []
    hyps: list[str] = []
    per_sample: list[dict[str, Any]] = []

    for sample in samples:
        img = preprocess_image(sample["image"]) if use_preprocess else sample["image"]
        pred = predict_fn(img)
        gt = sample["text"].strip()
        refs.append(gt)
        hyps.append(pred)

        entry: dict[str, Any] = {
            "filename": sample["filename"],
            "ground_truth": gt,
            "prediction": pred,
            "cer": round(float(jiwer.cer(gt, pred)), 4),
            "wer": round(float(jiwer.wer(gt, pred)), 4),
        }
        if judge is not None and rubric is not None:
            raw_judge = judge.judge_answer(
                extracted_text=pred, ground_truth=gt, rubric=rubric
            )
            entry["judge"] = validate_judge_output(
                raw_judge, extracted_text=pred, max_marks=float(rubric["max_marks"])
            )
        per_sample.append(entry)

    summary = compute_ocr_metrics(refs, hyps)
    return {"summary": summary, "samples": per_sample}


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate OCR model + Gemini AI Judge.")
    parser.add_argument(
        "--dataset-id",
        default=os.environ.get("EXAM_DATASET_ID", "your-team/exam-ocr-data"),
        help="HF Dataset ID or local directory with ground_truth.csv.",
    )
    parser.add_argument("--split", default="test", help="Dataset split to evaluate.")
    parser.add_argument("--image-col", default="image", help="Image column name.")
    parser.add_argument("--text-col", default="text", help="Ground truth text column name.")
    parser.add_argument("--max-samples", type=int, default=0, help="Limit samples (0 = all).")
    parser.add_argument(
        "--ocr-backend",
        choices=["hf", "gemini"],
        default="hf",
        help="Use fine-tuned Hugging Face model ('hf') or zero-shot Gemini ('gemini').",
    )
    parser.add_argument("--track", choices=["vlm", "trocr"], default="vlm", help="HF model type.")
    parser.add_argument(
        "--model-id",
        default=os.environ.get("EXAM_HUB_MODEL_ID", "your-team/exam-ocr-v0"),
        help="Hugging Face model repo ID or local checkpoint path.",
    )
    parser.add_argument(
        "--gemini-model", default="gemini-2.5-flash", help="Gemini model for OCR/Judge."
    )
    parser.add_argument("--preprocess", action="store_true", help="Apply OpenCV preprocessing.")
    parser.add_argument(
        "--compare-preprocess",
        action="store_true",
        help="Run both Raw and OpenCV-cleaned passes and report CER reduction.",
    )
    parser.add_argument("--run-judge", action="store_true", help="Run Gemini AI Judge rubric check.")
    parser.add_argument("--rubric", default=None, help="Path to rubric JSON file.")
    parser.add_argument("--output-json", default=None, help="Optional path to save full JSON report.")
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
    if args.ocr_backend == "gemini":
        gemini_ocr = GeminiClientWrapper(model_name=args.gemini_model)
        predict_fn = gemini_ocr.transcribe
    else:
        predict_fn = load_hf_ocr_predictor(args.model_id, track=args.track)

    report: dict[str, Any] = {}
    if args.compare_preprocess:
        raw_res = run_eval_pass(samples, predict_fn, use_preprocess=False)
        clean_res = run_eval_pass(samples, predict_fn, use_preprocess=True, judge=judge, rubric=rubric)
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
            samples, predict_fn, use_preprocess=args.preprocess, judge=judge, rubric=rubric
        )
        report = {"eval": res}
        print(
            f"CER: {res['summary']['cer']:.4f} | WER: {res['summary']['wer']:.4f} "
            f"(n={len(samples)}, preprocess={args.preprocess})"
        )

    if args.output_json:
        Path(args.output_json).write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Saved evaluation report -> {args.output_json}")


if __name__ == "__main__":
    main()
