"""COCO polygon-to-reading-order adapter for `ai-forever/school_notebooks_EN`."""

from __future__ import annotations

import json
import os
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterator

from huggingface_hub import hf_hub_download

from data_lake.adapters.base import BaseAdapter


def _poly_bbox(segmentation: list[list[float]]) -> tuple[float, float, float, float]:
    """Return (min_x, min_y, max_x, max_y) across COCO polygon points."""
    xs: list[float] = []
    ys: list[float] = []
    for ring in segmentation or []:
        xs.extend(ring[0::2])
        ys.extend(ring[1::2])
    if not xs or not ys:
        return (0.0, 0.0, 0.0, 0.0)
    return (min(xs), min(ys), max(xs), max(ys))


def assemble_coco_page_text(
    annotations: list[dict[str, Any]],
    *,
    allowed_category_ids: set[int] | None = None,
) -> tuple[str, list[dict[str, Any]]]:
    """Sort COCO word/line annotations top-to-bottom, left-to-right into page text."""
    tokens: list[dict[str, Any]] = []
    for ann in annotations:
        if allowed_category_ids is not None and ann.get("category_id") not in allowed_category_ids:
            continue
        attrs = ann.get("attributes") or {}
        word = str(attrs.get("translation") or "").strip()
        if not word:
            continue
        min_x, min_y, max_x, max_y = _poly_bbox(ann.get("segmentation") or [])
        tokens.append(
            {
                "word": word,
                "group_id": ann.get("group_id"),
                "category_id": ann.get("category_id"),
                "min_x": min_x,
                "mean_y": 0.5 * (min_y + max_y),
                "height": max(1.0, max_y - min_y),
            }
        )

    if not tokens:
        return "", []

    # Group words sharing the same explicit line `group_id` when present;
    # fall back to y-coordinate bucketing for ungrouped tokens.
    grouped: dict[Any, list[dict[str, Any]]] = defaultdict(list)
    ungrouped: list[dict[str, Any]] = []
    for tok in tokens:
        if tok["group_id"] is not None:
            grouped[("gid", tok["group_id"])].append(tok)
        else:
            ungrouped.append(tok)

    if ungrouped:
        ungrouped.sort(key=lambda t: t["mean_y"])
        line_idx = 0
        prev_y = ungrouped[0]["mean_y"]
        for tok in ungrouped:
            tol = max(12.0, 0.6 * tok["height"])
            if abs(tok["mean_y"] - prev_y) > tol:
                line_idx += 1
                prev_y = tok["mean_y"]
            grouped[("ybin", line_idx)].append(tok)

    lines_with_y: list[tuple[float, str]] = []
    for line_tokens in grouped.values():
        line_tokens.sort(key=lambda t: t["min_x"])
        avg_y = sum(t["mean_y"] for t in line_tokens) / len(line_tokens)
        line_str = " ".join(t["word"] for t in line_tokens)
        lines_with_y.append((avg_y, line_str))

    lines_with_y.sort(key=lambda pair: pair[0])
    full_text = "\n".join(line for _, line in lines_with_y)
    return full_text, tokens


class CocoNotebookAdapter(BaseAdapter):
    """Ingest full-page COCO notebook scans and transcripts from `ai-forever/school_notebooks_EN`."""

    def iter_raw_items(self, max_samples: int = 0) -> Iterator[dict[str, Any]]:
        repo_id = self.cfg["source_dataset"]
        kwargs = self.cfg.get("adapter_kwargs") or {}
        ann_files: dict[str, str] = kwargs.get(
            "annotation_files",
            {
                "train": "annotations_train.json",
                "validation": "annotations_val.json",
                "test": "annotations_test.json",
            },
        )
        zip_name = kwargs.get("images_zip", "images.zip")
        allowed_cats = set(kwargs.get("text_category_ids", [0, 1, 2]))
        token = os.environ.get("HF_TOKEN")

        zip_path = hf_hub_download(repo_id=repo_id, filename=zip_name, repo_type="dataset", token=token)

        with zipfile.ZipFile(zip_path, "r") as zf:
            # Index archive members by basename so nested folder prefixes inside zip resolve cleanly
            zip_by_name: dict[str, str] = {}
            for member in zf.namelist():
                if not member.endswith("/"):
                    zip_by_name[member] = member
                    zip_by_name[Path(member).name] = member

            yielded = 0
            for split_name, ann_filename in ann_files.items():
                ann_path = hf_hub_download(repo_id=repo_id, filename=ann_filename, repo_type="dataset", token=token)
                coco = json.loads(Path(ann_path).read_text(encoding="utf-8"))

                anns_by_img: dict[int, list[dict[str, Any]]] = defaultdict(list)
                for ann in coco.get("annotations", []):
                    anns_by_img[ann["image_id"]].append(ann)

                for img_meta in coco.get("images", []):
                    fname = img_meta["file_name"]
                    member_key = zip_by_name.get(fname) or zip_by_name.get(Path(fname).name)
                    if not member_key:
                        continue
                    page_text, token_meta = assemble_coco_page_text(
                        anns_by_img.get(img_meta["id"], []),
                        allowed_category_ids=allowed_cats,
                    )
                    if not page_text.strip():
                        continue
                    img_bytes = zf.read(member_key)
                    yield {
                        "image_payload": img_bytes,
                        "raw_text": page_text,
                        "upstream_id": f"{split_name}:{fname}",
                        "upstream_split": split_name,
                        "document_id": f"{repo_id}:{fname}",
                        "extra_metadata": {
                            "coco_image_id": img_meta["id"],
                            "file_name": fname,
                            "token_count": len(token_meta),
                        },
                    }
                    yielded += 1
                    if max_samples > 0 and yielded >= max_samples:
                        return
