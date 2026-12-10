"""Local exam folder & Stage B real-world Truth Set ingestion adapter."""

from __future__ import annotations

import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from PIL import Image

from data_lake.adapters.base import BaseAdapter, encode_image
from preprocess import preprocess_image


def _load_manifest_rows(root_dir: Path) -> list[dict[str, Any]]:
    for csv_name in ("ground_truth.csv", "metadata.csv"):
        p = root_dir / csv_name
        if p.exists():
            with p.open("r", encoding="utf-8-sig", newline="") as f:
                return list(csv.DictReader(f))
    json_p = root_dir / "ground_truth.json"
    if json_p.exists():
        return json.loads(json_p.read_text(encoding="utf-8"))
    raise FileNotFoundError(f"No ground_truth.csv, metadata.csv, or ground_truth.json in {root_dir}")


class LocalFolderAdapter(BaseAdapter):
    """Ingest verified handwritten exam sheets from a local folder into `samples.parquet`."""

    def iter_raw_items(self, max_samples: int = 0) -> Iterator[dict[str, Any]]:
        kwargs = self.cfg.get("adapter_kwargs") or {}
        root_dir = Path(kwargs["local_dir"])
        mask_header_ratio = float(kwargs.get("mask_header_ratio", 0.0))
        rows = _load_manifest_rows(root_dir)

        for idx, row in enumerate(rows):
            rel_img = row.get("file_name") or row.get("image") or row.get("image_path")
            if not rel_img:
                continue
            img_path = root_dir / rel_img
            if not img_path.exists():
                continue
            txt = row.get("text") if "text" in row else row.get("answer_text", "")
            img_obj: Any = img_path
            if mask_header_ratio > 0.0:
                img_obj = preprocess_image(img_path, mask_header=mask_header_ratio)

            yield {
                "image_payload": img_obj if isinstance(img_obj, Image.Image) else str(img_obj),
                "raw_text": txt,
                "upstream_id": f"{rel_img}:{idx}",
                "upstream_split": str(row.get("split", "")),
                "writer_id": str(row.get("writer_id", "")),
                "document_id": str(row.get("document_id", rel_img)),
                "pii_scrubbed": mask_header_ratio > 0.0 or bool(row.get("pii_scrubbed", False)),
                "extra_metadata": {"local_path": rel_img},
            }
            if max_samples > 0 and idx + 1 >= max_samples:
                return


def load_stage_b_grading_truth(
    truth_dir: str | Path,
    *,
    mask_header_ratio: float = 0.0,
) -> list[tuple[dict[str, Any], bytes]]:
    """Load isolated Stage B real-world Truth Set rows (`eval_only=True` enforced)."""
    root = Path(truth_dir)
    rows = _load_manifest_rows(root)
    now_utc = datetime.now(timezone.utc).isoformat()
    results: list[tuple[dict[str, Any], bytes]] = []

    for idx, row in enumerate(rows):
        rel_img = row.get("file_name") or row.get("image") or row.get("image_path")
        if not rel_img:
            continue
        img_path = root / rel_img
        if not img_path.exists():
            continue

        if mask_header_ratio > 0.0:
            pil_img = preprocess_image(img_path, mask_header=mask_header_ratio)
        else:
            with Image.open(img_path) as im:
                pil_img = im.convert("RGB")

        img_bytes, _, ext = encode_image(pil_img, mode="auto")
        sample_id = hashlib.sha256(f"stage_b:{rel_img}:{idx}".encode("utf-8")).hexdigest()[:24]
        rel_out = f"grading/images/{sample_id}.{ext}"

        rubric_val = row.get("rubric") or row.get("rubric_json") or {}
        rubric_str = rubric_val if isinstance(rubric_val, str) else json.dumps(rubric_val, ensure_ascii=False)

        record = {
            "sample_id": sample_id,
            "relative_image_path": rel_out,
            "source_url": f"local://{root.name}/{rel_img}",
            "question_id": str(row.get("question_id") or row.get("question_number") or "Q1"),
            "question_text": str(row.get("question_text") or ""),
            "rubric_json": rubric_str,
            "reference_answer": str(row.get("reference_answer") or ""),
            "human_transcript": str(row.get("text") or row.get("human_transcript") or ""),
            "human_awarded_marks": float(row.get("human_awarded_marks") or row.get("marks") or 0.0),
            "max_marks": float(row.get("max_marks") or 5.0),
            "grader_id": str(row.get("grader_id") or "human_truth"),
            "pii_scrubbed": mask_header_ratio > 0.0 or bool(row.get("pii_scrubbed", False)),
            "eval_only": True,
            "ingested_at_utc": now_utc,
        }
        results.append((record, img_bytes))
    return results
