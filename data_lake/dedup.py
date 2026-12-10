"""Exact SHA-256 and perceptual dHash deduplication across lake sources."""

from __future__ import annotations

from typing import Any


def hamming_distance_hex(hex_a: str, hex_b: str) -> int:
    """Compute bit Hamming distance between two equal-length hex digests."""
    return (int(hex_a, 16) ^ int(hex_b, 16)).bit_count()


def _priority_key(rec: dict[str, Any]) -> tuple[int, int, int]:
    """Higher tuple wins when keeping one of two duplicate images."""
    tier_rank = 1 if rec.get("source_trust_tier") == "tier1_gold" else 0
    gran_rank = {"page": 2, "paragraph": 1, "sentence": 0}.get(rec.get("granularity", ""), 0)
    pixels = int(rec.get("image_width") or 0) * int(rec.get("image_height") or 0)
    return (tier_rank, gran_rank, pixels)


def deduplicate_records(
    records: list[dict[str, Any]],
    *,
    max_hamming: int = 4,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Remove exact SHA-256 and near-duplicate dHash collisions, keeping higher quality."""
    # Sort highest priority first so the best representative is always retained
    ordered = sorted(records, key=_priority_key, reverse=True)
    kept: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    seen_sha: dict[str, str] = {}
    seen_phashes: list[tuple[int, str]] = []

    exact_dups = 0
    near_dups = 0
    dropped_examples: list[dict[str, str]] = []

    for rec in ordered:
        sid = rec["sample_id"]
        if sid in seen_ids:
            raise ValueError(
                f"Duplicate sample_id={sid!r} detected for {rec.get('source_dataset')} "
                f"(path={rec.get('relative_image_path')}); upstream_id must be unique per row."
            )
        seen_ids.add(sid)

        sha = rec["image_sha256"]
        if sha in seen_sha:
            exact_dups += 1
            if len(dropped_examples) < 50:
                dropped_examples.append(
                    {"dropped": rec["sample_id"], "kept": seen_sha[sha], "reason": "exact_sha256"}
                )
            continue

        ph_int = int(rec["image_phash"], 16)
        matched_id: str | None = None
        if max_hamming >= 0:
            for existing_int, existing_id in seen_phashes:
                if (ph_int ^ existing_int).bit_count() <= max_hamming:
                    matched_id = existing_id
                    break
        if matched_id is not None:
            near_dups += 1
            if len(dropped_examples) < 50:
                dropped_examples.append(
                    {"dropped": rec["sample_id"], "kept": matched_id, "reason": f"near_phash<={max_hamming}"}
                )
            continue

        seen_sha[sha] = rec["sample_id"]
        seen_phashes.append((ph_int, rec["sample_id"]))
        kept.append(rec)

    report = {
        "input_count": len(records),
        "kept_count": len(kept),
        "exact_sha256_duplicates": exact_dups,
        "near_phash_duplicates": near_dups,
        "max_hamming": max_hamming,
        "sample_drops": dropped_examples,
    }
    return kept, report
