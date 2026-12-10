"""Deterministic, leakage-safe code-level splitter for the unsplit Data Lake."""

from __future__ import annotations

import hashlib
from collections import defaultdict
from typing import Any


def _group_key(rec: dict[str, Any]) -> str:
    """Group pages by writer/document/near-hash bucket so related sheets stay together."""
    src = str(rec.get("source_dataset") or "")
    writer = str(rec.get("writer_id") or "").strip()
    if writer:
        return f"{src}::writer::{writer}"
    doc = str(rec.get("document_id") or "").strip()
    if doc:
        return f"{src}::doc::{doc}"
    ph = str(rec.get("image_phash") or "")[:8]
    return f"{src}::phash::{ph or rec.get('sample_id')}"


def _seeded_score(key: str, seed: int) -> float:
    digest = hashlib.sha256(f"{seed}:{key}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") / float(1 << 64)


def split_lake_records(
    records: list[dict[str, Any]],
    *,
    test_ratio: float = 0.15,
    val_ratio: float = 0.0,
    seed: int = 42,
    strategy: str = "group_hash",
    source_filter: str | None = None,
    granularity_filter: str | None = None,
    commercial_only: bool = False,
) -> dict[str, list[dict[str, Any]]]:
    """Partition unsplit lake records deterministically in code without writer/doc leakage.

    Returns dict with keys ``train``, ``validation``, ``test``.
    """
    filtered: list[dict[str, Any]] = []
    for rec in records:
        if rec.get("eval_only"):
            continue
        if source_filter and rec.get("source_dataset") != source_filter:
            continue
        if granularity_filter and rec.get("granularity") != granularity_filter:
            continue
        if commercial_only and not rec.get("commercial_ok"):
            continue
        filtered.append(rec)

    if strategy == "upstream":
        train_out, val_out, test_out = [], [], []
        for rec in filtered:
            sp = str(rec.get("upstream_split") or "train").lower()
            if sp == "test":
                test_out.append(rec)
            elif sp in ("validation", "val"):
                val_out.append(rec)
            else:
                train_out.append(rec)
        return {"train": train_out, "validation": val_out, "test": test_out}

    # Stratify per source_dataset so small exam datasets (e.g. school_notebooks_EN)
    # get proportional train/test representation while respecting group boundaries.
    by_source: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in filtered:
        by_source[str(rec.get("source_dataset") or "unknown")].append(rec)

    train_out, val_out, test_out = [], [], []
    for src, items in sorted(by_source.items()):
        if strategy == "stratified_source":
            groups: list[tuple[str, list[dict[str, Any]]]] = [
                (r["sample_id"], [r]) for r in items
            ]
        elif strategy == "group_hash":
            grp_map: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for r in items:
                grp_map[_group_key(r)].append(r)
            groups = sorted(grp_map.items(), key=lambda kv: kv[0])
        else:
            raise ValueError(f"Unknown split strategy: {strategy!r}")

        # Sort groups deterministically by seeded hash
        groups.sort(key=lambda kv: _seeded_score(kv[0], seed))
        total_items = len(items)
        target_test = int(round(total_items * test_ratio)) if test_ratio > 0 else 0
        target_val = int(round(total_items * val_ratio)) if val_ratio > 0 else 0

        # Ensure at least 1 test item if test_ratio > 0 and source has >= 2 groups
        if test_ratio > 0 and target_test == 0 and len(groups) >= 2:
            target_test = 1

        n_test = 0
        n_val = 0
        for _, grp_items in groups:
            if n_test < target_test and (len(items) - n_test - len(grp_items)) >= 1:
                test_out.extend(grp_items)
                n_test += len(grp_items)
            elif n_val < target_val and (len(items) - n_test - n_val - len(grp_items)) >= 1:
                val_out.extend(grp_items)
                n_val += len(grp_items)
            else:
                train_out.extend(grp_items)

    return {"train": train_out, "validation": val_out, "test": test_out}
