"""Quality auditing, baseline CER/WER backfill, source summaries, and Data Card rendering."""

from __future__ import annotations

import json
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

from data_lake.schema import OCR_SAMPLES_SCHEMA, SOURCE_SUMMARY_SCHEMA, records_to_arrow_table
from data_lake.storage import LakeStorage


def audit_record_quality(rec: dict[str, Any]) -> dict[str, Any]:
    """Attach non-destructive quality flags to a lake record."""
    flags: list[str] = list(rec.get("quality_flags") or [])
    w = int(rec.get("image_width") or 0)
    h = int(rec.get("image_height") or 0)
    if min(w, h) < 256:
        flags.append("low_res")
    ratio = max(w, h) / max(1, min(w, h))
    if ratio > 8.0:
        flags.append("extreme_aspect")
    if int(rec.get("word_count") or 0) < 3:
        flags.append("very_short_text")
    rec["quality_flags"] = sorted(set(flags))
    return rec


def _extract_eval_samples_from_report(report: dict[str, Any]) -> tuple[list[dict[str, Any]], str]:
    """Support all evaluate.py JSON layouts (`eval`, `preprocessed`, `raw`)."""
    for key in ("eval", "preprocessed", "raw"):
        if key in report and isinstance(report[key], dict):
            block = report[key]
            return list(block.get("samples") or []), str((block.get("summary") or {}).get("model_id") or "")
    return [], ""


def backfill_baseline_metrics(
    storage: LakeStorage,
    eval_report_path: str | Path,
    *,
    model_name: str = "",
    high_cer_threshold: float = 0.50,
) -> dict[str, Any]:
    """Join evaluate.py JSON output back into `metadata/samples.parquet` and source stats."""
    report = json.loads(Path(eval_report_path).read_text(encoding="utf-8"))
    eval_rows, detected_model = _extract_eval_samples_from_report(report)
    chosen_model = model_name or detected_model or "baseline_vlm"

    by_sample_id: dict[str, dict[str, Any]] = {}
    by_filename: dict[str, dict[str, Any]] = {}
    for row in eval_rows:
        if row.get("sample_id"):
            by_sample_id[str(row["sample_id"])] = row
        if row.get("filename"):
            by_filename[str(row["filename"])] = row

    table = storage.read_parquet("metadata/samples.parquet")
    records = table.to_pylist()
    updated = 0
    flagged = 0

    for rec in records:
        match = (
            by_sample_id.get(rec["sample_id"])
            or by_filename.get(rec["relative_image_path"])
            or by_filename.get(Path(rec["relative_image_path"]).name)
        )
        if not match:
            continue
        cer = float(match.get("cer", 0.0))
        wer = float(match.get("wer", 0.0))
        rec["baseline_model"] = chosen_model
        rec["baseline_cer"] = cer
        rec["baseline_wer"] = wer
        if cer >= high_cer_threshold:
            rec["label_quality"] = "high_cer_review"
            flagged += 1
        else:
            rec["label_quality"] = "clean"
        updated += 1

    storage.write_parquet("metadata/samples.parquet", records_to_arrow_table(records, OCR_SAMPLES_SCHEMA))
    summary_rows = build_source_summary(records)
    storage.write_parquet("manifests/source_summary.parquet", records_to_arrow_table(summary_rows, SOURCE_SUMMARY_SCHEMA))

    manifest = storage.read_json("manifests/manifest.json") if storage.exists("manifests/manifest.json") else {}
    manifest["last_eval_backfill"] = {
        "model": chosen_model,
        "updated_samples": updated,
        "high_cer_review_count": flagged,
        "high_cer_threshold": high_cer_threshold,
    }
    storage.write_json("manifests/manifest.json", manifest)
    storage.write_text("manifests/DATA_CARD.md", render_data_card(manifest, summary_rows))
    return manifest["last_eval_backfill"]


def build_source_summary(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Aggregate per-source counts, storage sizes, licenses, and baseline CER/WER."""
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        grouped[rec["source_dataset"]].append(rec)

    rows: list[dict[str, Any]] = []
    for src, items in sorted(grouped.items()):
        sample = items[0]
        cers = [float(r["baseline_cer"]) for r in items if r.get("baseline_cer") is not None]
        wers = [float(r["baseline_wer"]) for r in items if r.get("baseline_wer") is not None]
        high_noise = sum(1 for r in items if r.get("label_quality") == "high_cer_review")
        rows.append(
            {
                "source_dataset": src,
                "source_platform": sample["source_platform"],
                "source_url": sample["source_url"],
                "granularity": sample["granularity"],
                "license": sample["license"],
                "commercial_ok": bool(sample["commercial_ok"]),
                "source_trust_tier": sample["source_trust_tier"],
                "sample_count": len(items),
                "total_image_mb": round(sum(int(r["image_bytes"]) for r in items) / (1024.0 * 1024.0), 3),
                "avg_char_count": round(sum(int(r["char_count"]) for r in items) / len(items), 1),
                "avg_word_count": round(sum(int(r["word_count"]) for r in items) / len(items), 1),
                "scored_count": len(cers),
                "mean_baseline_cer": round(sum(cers) / len(cers), 4) if cers else None,
                "median_baseline_cer": round(statistics.median(cers), 4) if cers else None,
                "mean_baseline_wer": round(sum(wers) / len(wers), 4) if wers else None,
                "high_cer_review_count": high_noise,
            }
        )
    return rows


def render_data_card(manifest: dict[str, Any], summary_rows: list[dict[str, Any]]) -> str:
    """Generate a clean Markdown audit card stored alongside manifests in the lake."""
    lines = [
        "# Exam OCR Handwriting Data Lake Card",
        "",
        f"- **Schema Version:** `{manifest.get('schema_version', '1.0.0')}`",
        f"- **Language / Script:** English (`en` / `Latin`), page- and paragraph-level, human-verified only",
        f"- **Total Samples (Unsplit):** `{manifest.get('total_samples', 0)}`",
        f"- **Total Image Footprint:** `{manifest.get('total_image_mb', 0):.2f} MB`",
        f"- **Built At (UTC):** `{manifest.get('built_at_utc', '')}`",
        "",
        "## Source Breakdown & Provenance",
        "",
        "| Source Dataset | Granularity | License | Samples | Size (MB) | Avg Words | Mean CER | High-CER Flags |",
        "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in summary_rows:
        cer_str = f"{r['mean_baseline_cer']:.4f}" if r.get("mean_baseline_cer") is not None else "—"
        lines.append(
            f"| [{r['source_dataset']}]({r['source_url']}) | `{r['granularity']}` | `{r['license']}` | "
            f"{r['sample_count']} | {r['total_image_mb']:.2f} | {r['avg_word_count']:.1f} | {cer_str} | {r['high_cer_review_count']} |"
        )
    lines.extend(
        [
            "",
            "## Splitting Policy",
            "- The data lake is stored **unsplit** (`metadata/samples.parquet`).",
            "- Use `data_lake.splitter.split_lake_records(..., strategy='group_hash')` in code to create leakage-safe train/val/test partitions grouped by `writer_id` / `document_id` / `image_phash`.",
        ]
    )
    return "\n".join(lines) + "\n"
