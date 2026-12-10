"""Hugging Face Parquet adapters (direct PyArrow + HfApi, works without `datasets`)."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Iterator

import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download

from data_lake.adapters.base import BaseAdapter


def _infer_split_from_filename(filename: str, configured_splits: list[str]) -> str:
    lower = Path(filename).name.lower()
    for sp in configured_splits:
        if lower.startswith(sp.lower()) or f"/{sp.lower()}" in filename.lower():
            return sp
    for sp in ("train", "validation", "val", "test"):
        if sp in lower:
            return "validation" if sp == "val" else sp
    return "train"


class HFParquetAdapter(BaseAdapter):
    """Stream Parquet shards from a Hugging Face Dataset repo into lake records."""

    def iter_raw_items(self, max_samples: int = 0) -> Iterator[dict[str, Any]]:
        repo_id = self.cfg["source_dataset"]
        kwargs = self.cfg.get("adapter_kwargs") or {}
        splits = list(kwargs.get("splits") or ["train", "validation", "test"])
        image_col = kwargs.get("image_col", "image")
        text_col = kwargs.get("text_col", "text")
        filename_col = kwargs.get("filename_col")
        annotations_col = kwargs.get("annotations_col")
        writer_regex = kwargs.get("writer_prefix_regex")
        token = os.environ.get("HF_TOKEN")

        api = HfApi(token=token)
        all_files = api.list_repo_files(repo_id=repo_id, repo_type="dataset")
        parquet_files = sorted(f for f in all_files if f.lower().endswith(".parquet"))
        if not parquet_files:
            raise FileNotFoundError(f"No .parquet files found in HF dataset {repo_id}")

        yielded = 0
        for pq_rel in parquet_files:
            split_name = _infer_split_from_filename(pq_rel, splits)
            if splits and split_name not in splits:
                continue
            local_pq = hf_hub_download(
                repo_id=repo_id,
                filename=pq_rel,
                repo_type="dataset",
                token=token,
            )
            pf = pq.ParquetFile(local_pq)
            row_idx = 0
            for batch in pf.iter_batches(batch_size=64):
                rows = batch.to_pylist()
                for row in rows:
                    cur_idx = row_idx
                    row_idx += 1
                    img_payload = row.get(image_col)
                    if img_payload is None:
                        continue
                    fname = str(row.get(filename_col) or f"{Path(pq_rel).stem}_{cur_idx}") if filename_col else f"{Path(pq_rel).stem}_{cur_idx}"
                    writer_id = ""
                    if writer_regex and fname:
                        m = re.match(writer_regex, fname)
                        if m:
                            writer_id = m.group(1)

                    extra: dict[str, Any] = {"parquet_file": pq_rel}
                    if filename_col and row.get(filename_col):
                        extra["filename"] = row[filename_col]
                    if annotations_col and row.get(annotations_col) is not None:
                        extra["annotations"] = row[annotations_col]

                    yield {
                        "image_payload": img_payload,
                        "raw_text": row.get(text_col, ""),
                        "upstream_id": f"{split_name}:{fname}:{cur_idx}",
                        "upstream_split": split_name,
                        "writer_id": writer_id,
                        "document_id": f"{repo_id}:{fname}",
                        "extra_metadata": extra,
                    }
                    yielded += 1
                    if max_samples > 0 and yielded >= max_samples:
                        return


class HFAnswerScriptsAdapter(BaseAdapter):
    """Adapter for `gopika13/answer_scripts` (Parquet with base64 images + dataset.json)."""

    def iter_raw_items(self, max_samples: int = 0) -> Iterator[dict[str, Any]]:
        repo_id = self.cfg["source_dataset"]
        kwargs = self.cfg.get("adapter_kwargs") or {}
        pq_file = kwargs.get("parquet_file", "handwritten_code_dataset.parquet")
        image_col = kwargs.get("image_col", "image")
        text_col = kwargs.get("text_col", "code")
        token = os.environ.get("HF_TOKEN")

        local_pq = hf_hub_download(
            repo_id=repo_id,
            filename=pq_file,
            repo_type="dataset",
            token=token,
        )
        pf = pq.ParquetFile(local_pq)
        yielded = 0
        for batch in pf.iter_batches(batch_size=32):
            for idx, row in enumerate(batch.to_pylist()):
                yield {
                    "image_payload": row.get(image_col),
                    "raw_text": row.get(text_col, ""),
                    "upstream_id": f"parquet_{yielded}_{idx}",
                    "upstream_split": "train",
                    "document_id": f"{repo_id}:row_{yielded}",
                    "extra_metadata": {"source_file": pq_file},
                }
                yielded += 1
                if max_samples > 0 and yielded >= max_samples:
                    return
