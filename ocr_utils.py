"""Shared OCR prompts, image resizing, and exact/normalized metric helpers."""

from __future__ import annotations

import re
import statistics
import unicodedata
from typing import Any

from PIL import Image

HANDWRITING_OCR_PROMPT = (
    "Transcribe ONLY the handwritten text in this image verbatim as plain text. "
    "Preserve the writer's exact spelling, capitalization, punctuation, and line breaks. "
    "Ignore any printed questions, printed form labels, headers, or page numbers. "
    "Output plain text only—do not use markdown, bullet points, code fences, tags, or commentary."
)

# Backward-compatible alias imported by legacy callers
DIPLOMATIC_PROMPT = HANDWRITING_OCR_PROMPT

_QUOTE_MAP = str.maketrans({
    "\u2018": "'",
    "\u2019": "'",
    "\u201c": '"',
    "\u201d": '"',
    "\u2013": "-",
    "\u2014": "-",
    "\u00a0": " ",
})


def resize_image_for_vlm(image: Image.Image, max_pixels: int = 896 * 896) -> Image.Image:
    """Downscale an image proportionally if width * height exceeds max_pixels."""
    rgb = image.convert("RGB")
    if max_pixels <= 0:
        return rgb
    w, h = rgb.size
    if w * h <= max_pixels:
        return rgb
    scale = (max_pixels / float(w * h)) ** 0.5
    new_size = (max(1, int(w * scale)), max(1, int(h * scale)))
    return rgb.resize(new_size, Image.Resampling.LANCZOS)


def normalize_ocr_text(text: str) -> str:
    """Normalize whitespace, unicode quotes/dashes, and case for normalized CER/WER."""
    norm = unicodedata.normalize("NFKC", str(text or "")).translate(_QUOTE_MAP)
    norm = re.sub(r"\s+", " ", norm).strip().lower()
    return norm


def compute_dual_ocr_metrics(refs: list[str], hyps: list[str]) -> dict[str, float]:
    """Compute corpus-level and median exact + normalized CER/WER using jiwer."""
    import jiwer

    norm_refs = [normalize_ocr_text(r) for r in refs]
    norm_hyps = [normalize_ocr_text(h) for h in hyps]

    per_cer = [float(jiwer.cer(r, h)) for r, h in zip(refs, hyps)]
    per_norm_cer = [float(jiwer.cer(r, h)) for r, h in zip(norm_refs, norm_hyps)]

    return {
        "cer": round(float(jiwer.cer(refs, hyps)), 4),
        "wer": round(float(jiwer.wer(refs, hyps)), 4),
        "norm_cer": round(float(jiwer.cer(norm_refs, norm_hyps)), 4),
        "norm_wer": round(float(jiwer.wer(norm_refs, norm_hyps)), 4),
        "median_cer": round(statistics.median(per_cer), 4) if per_cer else 0.0,
        "median_norm_cer": round(statistics.median(per_norm_cer), 4) if per_norm_cer else 0.0,
    }


def compute_sample_ocr_metrics(gt: str, pred: str) -> dict[str, float]:
    """Compute exact and normalized CER/WER for a single (ground_truth, prediction) pair."""
    import jiwer

    norm_gt = normalize_ocr_text(gt)
    norm_pred = normalize_ocr_text(pred)
    return {
        "cer": round(float(jiwer.cer(gt, pred)), 4),
        "wer": round(float(jiwer.wer(gt, pred)), 4),
        "norm_cer": round(float(jiwer.cer(norm_gt, norm_pred)), 4),
        "norm_wer": round(float(jiwer.wer(norm_gt, norm_pred)), 4),
    }


def get_response_template_parts(model_id: str) -> tuple[str, str]:
    """Return chat template (instruction_part, response_part) markers for response-only loss."""
    lower = str(model_id or "").lower()
    if "gemma" in lower:
        return "<start_of_turn>user\n", "<start_of_turn>model\n"
    return "<|im_start|>user\n", "<|im_start|>assistant\n"
