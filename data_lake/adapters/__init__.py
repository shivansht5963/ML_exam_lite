"""Dataset ingestion adapters converting heterogeneous sources into canonical lake records."""

from data_lake.adapters.base import BaseAdapter, compute_dhash, compute_sha256, encode_image
from data_lake.adapters.coco_notebook_adapter import CocoNotebookAdapter
from data_lake.adapters.github_local_adapter import LocalFolderAdapter, load_stage_b_grading_truth
from data_lake.adapters.hf_parquet_adapter import HFAnswerScriptsAdapter, HFParquetAdapter

ADAPTER_REGISTRY: dict[str, type[BaseAdapter]] = {
    "hf_parquet": HFParquetAdapter,
    "hf_answer_scripts": HFAnswerScriptsAdapter,
    "coco_notebook": CocoNotebookAdapter,
    "local_folder": LocalFolderAdapter,
}

__all__ = [
    "BaseAdapter",
    "HFParquetAdapter",
    "HFAnswerScriptsAdapter",
    "CocoNotebookAdapter",
    "LocalFolderAdapter",
    "ADAPTER_REGISTRY",
    "compute_sha256",
    "compute_dhash",
    "encode_image",
    "load_stage_b_grading_truth",
]
