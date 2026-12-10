"""Canonical PyArrow schemas and strict validation for the Handwriting Data Lake."""

from __future__ import annotations

import re
from typing import Any

import pyarrow as pa

SCHEMA_VERSION = "1.0.0"

GRANULARITIES = frozenset({"page", "paragraph", "sentence"})
LABEL_PROVENANCES = frozenset({"human_verified"})
TRANSCRIPTION_STYLES = frozenset({"diplomatic", "normalized", "hybrid"})
TRUST_TIERS = frozenset({"tier1_gold", "tier2_curated"})
LABEL_QUALITIES = frozenset({"unscored", "clean", "high_cer_review"})
ALLOWED_LANGUAGES = frozenset({"en"})

MIN_IMAGE_WIDTH = 64
MIN_IMAGE_HEIGHT = 32

OCR_SAMPLES_SCHEMA = pa.schema([
    # Identity, Storage & Versioning
    ("sample_id", pa.string()),
    ("schema_version", pa.string()),
    ("storage_backend", pa.string()),
    ("relative_image_path", pa.string()),
    ("source_url", pa.string()),
    # Core OCR Payload
    ("text", pa.string()),
    ("raw_text", pa.string()),
    ("label_provenance", pa.string()),
    ("transcription_style", pa.string()),
    # Domain, Script & Leakage-Control Keys
    ("source_platform", pa.string()),
    ("source_dataset", pa.string()),
    ("upstream_split", pa.string()),
    ("granularity", pa.string()),
    ("language", pa.string()),
    ("script", pa.string()),
    ("domain", pa.string()),
    ("subject", pa.string()),
    ("writer_id", pa.string()),
    ("document_id", pa.string()),
    # Governance & PII
    ("license", pa.string()),
    ("commercial_ok", pa.bool_()),
    ("redistribution_allowed", pa.bool_()),
    ("pii_scrubbed", pa.bool_()),
    # Image Telemetry & Deduplication
    ("image_format", pa.string()),
    ("image_width", pa.int32()),
    ("image_height", pa.int32()),
    ("image_bytes", pa.int64()),
    ("image_sha256", pa.string()),
    ("image_phash", pa.string()),
    ("char_count", pa.int32()),
    ("word_count", pa.int32()),
    # Accuracy & Label-Quality Telemetry
    ("source_trust_tier", pa.string()),
    ("baseline_model", pa.string()),
    ("baseline_cer", pa.float32()),
    ("baseline_wer", pa.float32()),
    ("label_quality", pa.string()),
    ("quality_flags", pa.list_(pa.string())),
    # Audit & Extensibility
    ("ingested_at_utc", pa.string()),
    ("extra_metadata_json", pa.string()),
])

GRADING_TRUTH_SCHEMA = pa.schema([
    ("sample_id", pa.string()),
    ("relative_image_path", pa.string()),
    ("source_url", pa.string()),
    ("question_id", pa.string()),
    ("question_text", pa.string()),
    ("rubric_json", pa.string()),
    ("reference_answer", pa.string()),
    ("human_transcript", pa.string()),
    ("human_awarded_marks", pa.float32()),
    ("max_marks", pa.float32()),
    ("grader_id", pa.string()),
    ("pii_scrubbed", pa.bool_()),
    ("eval_only", pa.bool_()),
    ("ingested_at_utc", pa.string()),
])

SOURCE_SUMMARY_SCHEMA = pa.schema([
    ("source_dataset", pa.string()),
    ("source_platform", pa.string()),
    ("source_url", pa.string()),
    ("granularity", pa.string()),
    ("license", pa.string()),
    ("commercial_ok", pa.bool_()),
    ("source_trust_tier", pa.string()),
    ("sample_count", pa.int32()),
    ("total_image_mb", pa.float64()),
    ("avg_char_count", pa.float64()),
    ("avg_word_count", pa.float64()),
    ("scored_count", pa.int32()),
    ("mean_baseline_cer", pa.float32()),
    ("median_baseline_cer", pa.float32()),
    ("mean_baseline_wer", pa.float32()),
    ("high_cer_review_count", pa.int32()),
])


def normalize_text(raw: str) -> str:
    """Normalize line endings and trailing spaces without altering spelling."""
    if not raw:
        return ""
    text = raw.replace("\r\n", "\n").replace("\r", "\n")
    lines = [re.sub(r"[ \t]+$", "", line) for line in text.split("\n")]
    # Collapse 3+ consecutive blank lines down to 2
    cleaned = re.sub(r"\n{3,}", "\n\n", "\n".join(lines))
    return cleaned.strip()


def validate_ocr_record(rec: dict[str, Any]) -> tuple[bool, list[str]]:
    """Enforce strict English-only, human-verified, non-empty page/paragraph checks."""
    errors: list[str] = []
    if rec.get("language") not in ALLOWED_LANGUAGES:
        errors.append(f"Unsupported language={rec.get('language')!r}; English-only enforced.")
    if rec.get("label_provenance") not in LABEL_PROVENANCES:
        errors.append(f"Invalid label_provenance={rec.get('label_provenance')!r}")
    if rec.get("granularity") not in GRANULARITIES:
        errors.append(f"Invalid granularity={rec.get('granularity')!r}")
    if rec.get("transcription_style") not in TRANSCRIPTION_STYLES:
        errors.append(f"Invalid transcription_style={rec.get('transcription_style')!r}")
    if rec.get("source_trust_tier") not in TRUST_TIERS:
        errors.append(f"Invalid source_trust_tier={rec.get('source_trust_tier')!r}")

    text = str(rec.get("text") or "").strip()
    if not text:
        errors.append("Empty ground-truth text (unlabeled samples are excluded).")

    w = int(rec.get("image_width") or 0)
    h = int(rec.get("image_height") or 0)
    if w < MIN_IMAGE_WIDTH or h < MIN_IMAGE_HEIGHT:
        errors.append(f"Image too small ({w}x{h}); min {MIN_IMAGE_WIDTH}x{MIN_IMAGE_HEIGHT}.")

    for req in ("sample_id", "relative_image_path", "source_url", "source_dataset", "image_sha256", "image_phash"):
        if not str(rec.get(req) or "").strip():
            errors.append(f"Missing required field '{req}'.")

    return (len(errors) == 0, errors)


def records_to_arrow_table(records: list[dict[str, Any]], schema: pa.Schema) -> pa.Table:
    """Convert a list of record dicts into a strictly typed PyArrow Table."""
    columns: dict[str, list[Any]] = {field.name: [] for field in schema}
    for rec in records:
        for field in schema:
            columns[field.name].append(rec.get(field.name))
    arrays = [pa.array(columns[field.name], type=field.type) for field in schema]
    return pa.Table.from_arrays(arrays, schema=schema)
