"""Kaggle-first Handwriting OCR & Exam-Grading Data Lake package."""

from data_lake.schema import (
    GRADING_TRUTH_SCHEMA,
    OCR_SAMPLES_SCHEMA,
    SCHEMA_VERSION,
    SOURCE_SUMMARY_SCHEMA,
    normalize_text,
    records_to_arrow_table,
    validate_ocr_record,
)
from data_lake.splitter import split_lake_records
from data_lake.storage import (
    HFLakeStorage,
    LakeStorage,
    LocalLakeStorage,
    S3LakeStorage,
    open_storage,
)

__all__ = [
    "SCHEMA_VERSION",
    "OCR_SAMPLES_SCHEMA",
    "GRADING_TRUTH_SCHEMA",
    "SOURCE_SUMMARY_SCHEMA",
    "normalize_text",
    "validate_ocr_record",
    "records_to_arrow_table",
    "split_lake_records",
    "LakeStorage",
    "LocalLakeStorage",
    "HFLakeStorage",
    "S3LakeStorage",
    "open_storage",
]
