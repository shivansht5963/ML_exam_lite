"""Shared Data Lake loaders for train.py and evaluate.py."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from PIL import Image

from data_lake.splitter import split_lake_records
from data_lake.storage import LocalLakeStorage, open_storage


def is_data_lake_target(dataset_id: str) -> bool:
    """Return True when dataset_id points to a Data Lake root (`s3://`, `hf://`, or local/Kaggle lake)."""
    if not dataset_id:
        return False
    if dataset_id.startswith(("s3://", "hf://")):
        return True
    p = Path(dataset_id)
    return (p / "metadata" / "samples.parquet").exists()


def _resolve_image_path_or_pil(storage: Any, rel_path: str) -> str | Image.Image:
    """Return local path on disk for LocalLakeStorage (zero RAM overhead) or PIL Image for remote."""
    if isinstance(storage, LocalLakeStorage):
        return str(storage._resolve(rel_path))
    return storage.read_image(rel_path)


def load_lake_training_splits(
    dataset_id: str,
    *,
    image_col: str = "image",
    text_col: str = "text",
    val_ratio: float = 0.10,
    test_ratio: float = 0.15,
    seed: int = 42,
    strategy: str = "group_hash",
    source_filter: str | None = None,
    granularity_filter: str | None = None,
    commercial_only: bool = False,
    max_samples: int = 0,
    decode_images: bool = False,
):
    """Load leakage-safe train and validation splits from an unsplit Data Lake.

    By default `decode_images=False`, returning an `image_path` column alongside `text`
    so callers can preprocess/cache lazily without holding all full-page images in RAM.
    """
    from datasets import Dataset, Image as HFImage

    storage = open_storage(dataset_id)
    table = storage.read_parquet("metadata/samples.parquet")
    records = table.to_pylist()

    splits = split_lake_records(
        records,
        test_ratio=test_ratio,
        val_ratio=val_ratio,
        seed=seed,
        strategy=strategy,
        source_filter=source_filter,
        granularity_filter=granularity_filter,
        commercial_only=commercial_only,
    )
    train_recs = splits["train"]
    val_recs = splits["validation"]
    test_recs = splits["test"]

    # Hard anti-leakage guard: held-out test sample_ids must never enter train or val
    test_ids = {r["sample_id"] for r in test_recs}
    train_ids = {r["sample_id"] for r in train_recs}
    val_ids = {r["sample_id"] for r in val_recs}
    if train_ids & test_ids:
        raise RuntimeError(f"Split leakage detected: {len(train_ids & test_ids)} test samples in train!")
    if val_ids & test_ids:
        raise RuntimeError(f"Split leakage detected: {len(val_ids & test_ids)} test samples in val!")

    if max_samples > 0:
        train_recs = train_recs[:max_samples]

    def _resolve_paths(items: list[dict[str, Any]]) -> list[str]:
        if isinstance(storage, LocalLakeStorage):
            return [str(storage._resolve(r["relative_image_path"])) for r in items]
        cache_root = storage.cache_dir if hasattr(storage, "cache_dir") else Path("./.lake_cache")
        cache_root.mkdir(parents=True, exist_ok=True)
        local_paths: list[str] = []
        for r in items:
            rel = r["relative_image_path"]
            dst = cache_root / rel
            if not dst.exists():
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(storage.read_bytes(rel))
            local_paths.append(str(dst))
        return local_paths

    def _to_hf_ds(items: list[dict[str, Any]]) -> Dataset | None:
        if not items:
            return None
        paths = _resolve_paths(items)
        payload: dict[str, Any] = {
            "image_path": paths,
            text_col: [r["text"] for r in items],
            "sample_id": [r["sample_id"] for r in items],
            "source_dataset": [r["source_dataset"] for r in items],
        }
        if decode_images:
            payload[image_col] = paths
            return Dataset.from_dict(payload).cast_column(image_col, HFImage())
        return Dataset.from_dict(payload)

    return _to_hf_ds(train_recs), _to_hf_ds(val_recs)


def load_lake_eval_samples(
    dataset_id: str,
    *,
    split: str = "test",
    eval_all: bool = False,
    stage_b_truth: bool = False,
    test_ratio: float = 0.15,
    val_ratio: float = 0.0,
    seed: int = 42,
    strategy: str = "group_hash",
    source_filter: str | None = None,
    granularity_filter: str | None = None,
    commercial_only: bool = False,
    max_samples: int = 0,
    lazy_images: bool = True,
) -> list[dict[str, Any]]:
    """Load evaluation samples from `metadata/samples.parquet` or Stage B `grading_truth.parquet`."""
    storage = open_storage(dataset_id)

    if stage_b_truth:
        table = storage.read_parquet("grading/grading_truth.parquet")
        rows = table.to_pylist()
        if max_samples > 0:
            rows = rows[:max_samples]
        samples: list[dict[str, Any]] = []
        for r in rows:
            rel = r["relative_image_path"]
            img_obj = _resolve_image_path_or_pil(storage, rel)
            is_path = isinstance(img_obj, str)
            rubric = json.loads(r["rubric_json"]) if r.get("rubric_json") else None
            samples.append(
                {
                    "image": None if (lazy_images and is_path) else (Image.open(img_obj).convert("RGB") if is_path else img_obj),
                    "image_path": img_obj if is_path else None,
                    "text": r.get("human_transcript") or "",
                    "filename": rel,
                    "sample_id": r["sample_id"],
                    "source_dataset": "stage_b_grading_truth",
                    "rubric": rubric,
                    "human_awarded_marks": r.get("human_awarded_marks"),
                    "max_marks": r.get("max_marks"),
                }
            )
        return samples

    table = storage.read_parquet("metadata/samples.parquet")
    records = table.to_pylist()

    if eval_all:
        chosen = [
            r
            for r in records
            if (not source_filter or r.get("source_dataset") == source_filter)
            and (not granularity_filter or r.get("granularity") == granularity_filter)
            and (not commercial_only or r.get("commercial_ok"))
        ]
    else:
        splits = split_lake_records(
            records,
            test_ratio=test_ratio,
            val_ratio=val_ratio,
            seed=seed,
            strategy=strategy,
            source_filter=source_filter,
            granularity_filter=granularity_filter,
            commercial_only=commercial_only,
        )
        key = "validation" if split in ("val", "validation") else ("train" if split == "train" else "test")
        chosen = splits[key]

    if max_samples > 0:
        chosen = chosen[:max_samples]

    out: list[dict[str, Any]] = []
    for r in chosen:
        rel = r["relative_image_path"]
        img_obj = _resolve_image_path_or_pil(storage, rel)
        is_path = isinstance(img_obj, str)
        pil = None if (lazy_images and is_path) else (Image.open(img_obj).convert("RGB") if is_path else img_obj)
        out.append(
            {
                "image": pil,
                "image_path": img_obj if is_path else None,
                "text": r["text"],
                "filename": rel,
                "sample_id": r["sample_id"],
                "source_dataset": r["source_dataset"],
                "granularity": r["granularity"],
            }
        )
    return out


def open_sample_image(sample: dict[str, Any]) -> Image.Image:
    """Resolve PIL RGB image lazily from `image` or `image_path`."""
    if sample.get("image") is not None:
        return sample["image"]
    img_path = sample.get("image_path")
    if not img_path:
        raise KeyError("Sample contains neither 'image' nor 'image_path'.")
    with Image.open(img_path) as im:
        return im.convert("RGB")


def compute_per_source_breakdown(sample_rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Compute mean CER/WER per `source_dataset` from evaluate.py output rows."""
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in sample_rows:
        src = row.get("source_dataset")
        if src:
            grouped[str(src)].append(row)

    breakdown: dict[str, dict[str, Any]] = {}
    for src, items in sorted(grouped.items()):
        entry: dict[str, Any] = {
            "num_samples": len(items),
            "mean_cer": round(sum(float(x["cer"]) for x in items) / len(items), 4),
            "mean_wer": round(sum(float(x["wer"]) for x in items) / len(items), 4),
        }
        if all("norm_cer" in x for x in items):
            entry["mean_norm_cer"] = round(sum(float(x["norm_cer"]) for x in items) / len(items), 4)
            entry["mean_norm_wer"] = round(sum(float(x["norm_wer"]) for x in items) / len(items), 4)
        breakdown[src] = entry
    return breakdown
