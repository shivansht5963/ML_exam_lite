"""CLI orchestrator to build, audit, and publish the Kaggle-first Handwriting Data Lake."""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from data_lake.adapters import ADAPTER_REGISTRY, load_stage_b_grading_truth
from data_lake.dedup import deduplicate_records
from data_lake.quality import (
    audit_record_quality,
    backfill_baseline_metrics,
    build_source_summary,
    render_data_card,
)
from data_lake.schema import (
    GRADING_TRUTH_SCHEMA,
    OCR_SAMPLES_SCHEMA,
    SCHEMA_VERSION,
    SOURCE_SUMMARY_SCHEMA,
    records_to_arrow_table,
)
from data_lake.storage import HFLakeStorage, LocalLakeStorage, S3LakeStorage, open_storage

DEFAULT_REGISTRY_PATH = Path(__file__).resolve().parent / "registry" / "sources.yaml"


def load_source_registry(registry_path: Path = DEFAULT_REGISTRY_PATH) -> list[dict[str, Any]]:
    data = yaml.safe_load(registry_path.read_text(encoding="utf-8"))
    return list(data.get("sources") or [])


def _load_checkpoint_ids(ckpt_path: Path) -> set[str]:
    if not ckpt_path.exists():
        return set()
    ids: set[str] = set()
    for line in ckpt_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            ids.add(json.loads(line)["sample_id"])
        except Exception:
            continue
    return ids


def build_data_lake(
    *,
    output_dir: str | Path,
    registry_path: Path = DEFAULT_REGISTRY_PATH,
    source_ids: list[str] | None = None,
    include_sentences: bool = False,
    max_total_samples: int = 5000,
    max_per_source: int = 0,
    image_mode: str = "auto",
    kaggle_slug: str | None = None,
    publish_kaggle: bool = False,
    kaggle_public: bool = False,
    mirror_hf: str | None = None,
    mirror_s3: str | None = None,
    s3_endpoint_url: str | None = None,
) -> dict[str, Any]:
    """Ingest verified English page/paragraph sources into a Kaggle-ready Data Lake bundle."""
    storage = LocalLakeStorage(output_dir)
    ckpt_path = Path(output_dir) / "manifests" / "ingest_checkpoint.jsonl"
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    done_ids = _load_checkpoint_ids(ckpt_path)

    sources = load_source_registry(registry_path)
    selected: list[dict[str, Any]] = []
    for cfg in sources:
        if source_ids:
            if cfg["id"] in source_ids or cfg["source_dataset"] in source_ids:
                selected.append(cfg)
        else:
            if cfg.get("enabled") or (include_sentences and cfg["id"] == "iam_sentences"):
                selected.append(cfg)

    raw_records: list[dict[str, Any]] = []
    image_blobs: dict[str, bytes] = {}
    skipped_sources: list[dict[str, str]] = []

    for cfg in selected:
        if max_total_samples > 0 and len(raw_records) >= max_total_samples:
            break
        if cfg.get("requires_hf_auth") and not os.environ.get("HF_TOKEN"):
            msg = f"Skipped {cfg['source_dataset']} (gated dataset requires HF_TOKEN)."
            print(f"[WARN] {msg}", flush=True)
            skipped_sources.append({"id": cfg["id"], "reason": msg})
            continue

        adapter_key = cfg.get("adapter")
        if adapter_key not in ADAPTER_REGISTRY:
            skipped_sources.append({"id": cfg["id"], "reason": f"Unsupported adapter {adapter_key!r}"})
            continue

        remaining = (max_total_samples - len(raw_records)) if max_total_samples > 0 else 0
        per_cap = max_per_source if max_per_source > 0 else int(cfg.get("max_samples") or 0)
        if remaining > 0 and per_cap > 0:
            cap = min(remaining, per_cap)
        else:
            cap = remaining or per_cap

        print(f"[INGEST] {cfg['id']} ({cfg['source_dataset']}) cap={cap or 'all'}...", flush=True)
        adapter = ADAPTER_REGISTRY[adapter_key](cfg, image_mode=image_mode, storage_backend="kaggle")
        count_for_src = 0
        try:
            for rec, img_bytes in adapter.iter_records(max_samples=cap):
                audit_record_quality(rec)
                raw_records.append(rec)
                image_blobs[rec["sample_id"]] = img_bytes
                count_for_src += 1
            print(f"  -> collected {count_for_src} validated samples.", flush=True)
        except Exception as exc:
            msg = f"Failed ingesting {cfg['source_dataset']}: {type(exc).__name__}: {exc}"
            print(f"[WARN] {msg}", flush=True)
            skipped_sources.append({"id": cfg["id"], "reason": msg})

    if not raw_records:
        raise RuntimeError("No validated samples were ingested. Check network/HF_TOKEN/sources.")

    kept_records, dedup_report = deduplicate_records(raw_records)
    print(
        f"[DEDUP] {dedup_report['input_count']} -> {dedup_report['kept_count']} "
        f"(exact={dedup_report['exact_sha256_duplicates']}, near={dedup_report['near_phash_duplicates']})",
        flush=True,
    )

    # Write images resumable (skip already-present files logged in checkpoint)
    written_images = 0
    with ckpt_path.open("a", encoding="utf-8") as ckpt_f:
        for rec in kept_records:
            sid = rec["sample_id"]
            rel = rec["relative_image_path"]
            if sid in done_ids and storage.exists(rel):
                continue
            storage.write_bytes(
                rel,
                image_blobs[sid],
                content_type="image/jpeg" if rec["image_format"] == "JPEG" else "image/png",
            )
            ckpt_f.write(json.dumps({"sample_id": sid, "path": rel}) + "\n")
            written_images += 1

    # Write zstd Parquet + manifests
    samples_table = records_to_arrow_table(kept_records, OCR_SAMPLES_SCHEMA)
    storage.write_parquet("metadata/samples.parquet", samples_table, compression="zstd")

    summary_rows = build_source_summary(kept_records)
    storage.write_parquet(
        "manifests/source_summary.parquet",
        records_to_arrow_table(summary_rows, SOURCE_SUMMARY_SCHEMA),
        compression="zstd",
    )

    total_mb = round(sum(int(r["image_bytes"]) for r in kept_records) / (1024.0 * 1024.0), 3)
    manifest: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "built_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_samples": len(kept_records),
        "total_image_mb": total_mb,
        "written_new_images": written_images,
        "dedup": dedup_report,
        "skipped_sources": skipped_sources,
        "sources": summary_rows,
    }
    storage.write_json("manifests/manifest.json", manifest)
    storage.write_json("manifests/sources_snapshot.json", selected)
    storage.write_text("manifests/DATA_CARD.md", render_data_card(manifest, summary_rows))

    if kaggle_slug:
        storage.write_kaggle_metadata(kaggle_slug)

    if publish_kaggle:
        if not kaggle_slug:
            raise ValueError("--kaggle-slug (e.g. '<user>/exam-ocr-datalake') is required with --publish-kaggle")
        print(f"[KAGGLE] Publishing dataset bundle -> {kaggle_slug} (public={kaggle_public})...", flush=True)
        out = storage.publish_to_kaggle(
            kaggle_slug,
            public=kaggle_public,
            version_notes=f"Build {len(kept_records)} clean English page/paragraph samples ({total_mb:.1f} MB)",
        )
        print(out, flush=True)

    if mirror_hf:
        hf_store = HFLakeStorage(mirror_hf)
        hf_store.upload_directory(output_dir, private=True, commit_message=f"Mirror {len(kept_records)} lake samples")
        print(f"[MIRROR] Synced to HF Hub -> {mirror_hf}", flush=True)

    if mirror_s3:
        s3_store = open_storage(mirror_s3, endpoint_url=s3_endpoint_url)
        if not isinstance(s3_store, S3LakeStorage):
            raise ValueError(f"--mirror-s3 must start with s3://, got {mirror_s3!r}")
        cnt = s3_store.sync_directory(output_dir)
        print(f"[MIRROR] Uploaded {cnt} new objects to {mirror_s3}", flush=True)

    return manifest


def register_grading_truth(
    *,
    output_dir: str | Path,
    truth_dir: str | Path,
    mask_header_ratio: float = 0.0,
) -> int:
    """Register isolated Stage B real-world Truth Set rows (`eval_only=True`)."""
    storage = LocalLakeStorage(output_dir)
    pairs = load_stage_b_grading_truth(truth_dir, mask_header_ratio=mask_header_ratio)
    if not pairs:
        raise ValueError(f"No valid grading truth samples found in {truth_dir}")

    rows: list[dict[str, Any]] = []
    for rec, img_bytes in pairs:
        storage.write_bytes(rec["relative_image_path"], img_bytes)
        rows.append(rec)

    table = records_to_arrow_table(rows, GRADING_TRUTH_SCHEMA)
    storage.write_parquet("grading/grading_truth.parquet", table, compression="zstd")
    print(f"[STAGE-B] Registered {len(rows)} eval-only grading truth rows -> grading/grading_truth.parquet")
    return len(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build & publish Kaggle-first Handwriting OCR Data Lake.")
    parser.add_argument("--output-dir", default="./_kaggle_lake", help="Local staging directory for Kaggle bundle.")
    parser.add_argument("--sources", nargs="*", default=None, help="Optional subset of source IDs or HF repo names.")
    parser.add_argument("--include-sentences", action="store_true", help="Include IAM_Sentences cap to top up corpus.")
    parser.add_argument("--max-total-samples", type=int, default=5000, help="Total sample cap (default 5000, 0=unlimited).")
    parser.add_argument("--max-per-source", type=int, default=0, help="Optional cap per source (useful for dry-runs).")
    parser.add_argument("--image-mode", choices=["auto", "png", "jpeg"], default="auto")
    parser.add_argument("--kaggle-slug", default=None, help="Target Kaggle slug e.g. 'username/exam-ocr-datalake'.")
    parser.add_argument("--publish-kaggle", action="store_true", help="Upload bundle to Kaggle Private Dataset via CLI.")
    parser.add_argument("--kaggle-public", action="store_true", help="Make Kaggle dataset public (default: private).")
    parser.add_argument("--mirror-hf", default=None, help="Optional HF repo mirror e.g. 'hf://datasets/user/lake'.")
    parser.add_argument("--mirror-s3", default=None, help="Optional S3 mirror e.g. 's3://bucket/prefix'.")
    parser.add_argument("--s3-endpoint-url", default=None, help="Optional S3 endpoint (Backblaze B2 / Cloudflare R2).")
    parser.add_argument("--sync-eval-json", default=None, help="Backfill baseline CER/WER from evaluate.py JSON.")
    parser.add_argument("--eval-model-name", default="", help="Model name label when backfilling eval metrics.")
    parser.add_argument("--register-grading-truth", default=None, help="Folder of Stage B real-world exam truth sheets.")
    parser.add_argument("--mask-header-ratio", type=float, default=0.0, help="Optional top PII header mask ratio.")
    args = parser.parse_args()

    if args.sync_eval_json:
        storage = open_storage(args.output_dir)
        res = backfill_baseline_metrics(storage, args.sync_eval_json, model_name=args.eval_model_name)
        print(f"Backfilled evaluation metrics: {json.dumps(res)}")
        return

    if args.register_grading_truth:
        register_grading_truth(
            output_dir=args.output_dir,
            truth_dir=args.register_grading_truth,
            mask_header_ratio=args.mask_header_ratio,
        )
        return

    manifest = build_data_lake(
        output_dir=args.output_dir,
        source_ids=args.sources,
        include_sentences=args.include_sentences,
        max_total_samples=args.max_total_samples,
        max_per_source=args.max_per_source,
        image_mode=args.image_mode,
        kaggle_slug=args.kaggle_slug,
        publish_kaggle=args.publish_kaggle,
        kaggle_public=args.kaggle_public,
        mirror_hf=args.mirror_hf,
        mirror_s3=args.mirror_s3,
        s3_endpoint_url=args.s3_endpoint_url,
    )
    print(
        f"Data Lake ready at {args.output_dir}: {manifest['total_samples']} samples, "
        f"{manifest['total_image_mb']:.2f} MB"
    )


if __name__ == "__main__":
    main()
