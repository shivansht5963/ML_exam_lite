"""Swappable storage backends for the Handwriting Data Lake.

Primary backend: Kaggle Private Dataset / Local Directory (`LocalLakeStorage`),
which produces a self-contained bundle with `dataset-metadata.json`, `images/`,
`metadata/samples.parquet`, `grading/`, and `manifests/` ready for `kaggle datasets
create/version` and read-only `/kaggle/input/<slug>` mounting.

Optional mirrors: Hugging Face Hub (`HFLakeStorage`, 100 GB free private) and
S3-compatible object storage (`S3LakeStorage`, Backblaze B2 / Cloudflare R2 / AWS S3).
"""

from __future__ import annotations

import concurrent.futures
import io
import json
import os
import subprocess
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image


class LakeStorage(ABC):
    """Abstract interface over Local/Kaggle, Hugging Face Hub, and S3 storage."""

    backend_name: str = "local"

    @abstractmethod
    def exists(self, rel_path: str) -> bool:
        """Return True if rel_path exists in the store."""

    @abstractmethod
    def write_bytes(self, rel_path: str, data: bytes, content_type: str = "application/octet-stream") -> None:
        """Persist raw bytes at rel_path."""

    @abstractmethod
    def read_bytes(self, rel_path: str) -> bytes:
        """Read raw bytes from rel_path."""

    def write_text(self, rel_path: str, text: str) -> None:
        self.write_bytes(rel_path, text.encode("utf-8"), content_type="text/plain; charset=utf-8")

    def read_text(self, rel_path: str) -> str:
        return self.read_bytes(rel_path).decode("utf-8")

    def write_json(self, rel_path: str, obj: Any) -> None:
        self.write_bytes(
            rel_path,
            json.dumps(obj, indent=2, ensure_ascii=False).encode("utf-8"),
            content_type="application/json",
        )

    def read_json(self, rel_path: str) -> Any:
        return json.loads(self.read_text(rel_path))

    def read_image(self, rel_path: str) -> Image.Image:
        raw = self.read_bytes(rel_path)
        return Image.open(io.BytesIO(raw)).convert("RGB")

    def write_parquet(self, rel_path: str, table: pa.Table, compression: str = "zstd") -> None:
        buf = pa.BufferOutputStream()
        pq.write_table(table, buf, compression=compression, use_dictionary=True)
        self.write_bytes(rel_path, buf.getvalue().to_pybytes(), content_type="application/vnd.apache.parquet")

    def read_parquet(self, rel_path: str) -> pa.Table:
        raw = self.read_bytes(rel_path)
        return pq.read_table(pa.BufferReader(raw))


class LocalLakeStorage(LakeStorage):
    """Local filesystem & Kaggle `/kaggle/input/<slug>` storage backend."""

    backend_name = "kaggle"

    def __init__(self, root_dir: str | Path):
        self.root = Path(root_dir)

    def _resolve(self, rel_path: str) -> Path:
        clean = rel_path.lstrip("/").replace("\\", "/")
        return self.root / clean

    def exists(self, rel_path: str) -> bool:
        return self._resolve(rel_path).exists()

    def write_bytes(self, rel_path: str, data: bytes, content_type: str = "application/octet-stream") -> None:
        target = self._resolve(rel_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)

    def read_bytes(self, rel_path: str) -> bytes:
        return self._resolve(rel_path).read_bytes()

    def read_image(self, rel_path: str) -> Image.Image:
        path = self._resolve(rel_path)
        with Image.open(path) as img:
            return img.convert("RGB")

    def write_parquet(self, rel_path: str, table: pa.Table, compression: str = "zstd") -> None:
        target = self._resolve(rel_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(table, target, compression=compression, use_dictionary=True)

    def read_parquet(self, rel_path: str) -> pa.Table:
        return pq.read_table(self._resolve(rel_path))

    def write_kaggle_metadata(
        self,
        dataset_slug: str,
        title: str = "Exam OCR Handwriting Data Lake",
        licenses: list[dict[str, str]] | None = None,
    ) -> Path:
        """Write Kaggle `dataset-metadata.json` into the root folder for `kaggle datasets`."""
        if "/" not in dataset_slug:
            raise ValueError(f"dataset_slug must be '<username>/<slug>', got {dataset_slug!r}")
        meta = {
            "title": title,
            "id": dataset_slug,
            "licenses": licenses or [{"name": "other"}],
        }
        meta_path = self.root / "dataset-metadata.json"
        self.root.mkdir(parents=True, exist_ok=True)
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return meta_path

    def publish_to_kaggle(
        self,
        dataset_slug: str,
        *,
        title: str = "Exam OCR Handwriting Data Lake",
        public: bool = False,
        version_notes: str = "Automated data lake build",
    ) -> str:
        """Create or update a Kaggle Dataset directly from `self.root` via Kaggle CLI."""
        self.write_kaggle_metadata(dataset_slug, title=title)
        status_proc = subprocess.run(
            ["kaggle", "datasets", "status", dataset_slug],
            capture_output=True,
            text=True,
        )
        dataset_exists = status_proc.returncode == 0
        if dataset_exists:
            cmd = [
                "kaggle",
                "datasets",
                "version",
                "-p",
                str(self.root),
                "-m",
                version_notes,
                "--dir-mode",
                "zip",
            ]
        else:
            cmd = [
                "kaggle",
                "datasets",
                "create",
                "-p",
                str(self.root),
                "--dir-mode",
                "zip",
            ]
            if public:
                cmd.append("--public")

        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(
                f"Kaggle publish failed (exit {proc.returncode}):\n{proc.stdout}\n{proc.stderr}"
            )
        return proc.stdout.strip()


class HFLakeStorage(LakeStorage):
    """Optional Hugging Face Hub Dataset mirror (`hf://datasets/<owner>/<repo>`)."""

    backend_name = "hf"

    def __init__(self, repo_id: str, token: str | None = None, cache_dir: str | Path | None = None):
        from huggingface_hub import HfApi

        self.repo_id = repo_id.replace("hf://datasets/", "").strip("/")
        self.token = token or os.environ.get("HF_TOKEN")
        self.api = HfApi(token=self.token)
        self.cache_dir = Path(cache_dir) if cache_dir else Path.home() / ".cache" / "ml_lite_hf_lake" / self.repo_id.replace("/", "__")

    def exists(self, rel_path: str) -> bool:
        clean = rel_path.lstrip("/").replace("\\", "/")
        try:
            return self.api.file_exists(self.repo_id, clean, repo_type="dataset")
        except Exception:
            return False

    def write_bytes(self, rel_path: str, data: bytes, content_type: str = "application/octet-stream") -> None:
        clean = rel_path.lstrip("/").replace("\\", "/")
        self.api.create_repo(self.repo_id, repo_type="dataset", private=True, exist_ok=True)
        self.api.upload_file(
            path_or_fileobj=io.BytesIO(data),
            path_in_repo=clean,
            repo_id=self.repo_id,
            repo_type="dataset",
            commit_message=f"Update {clean}",
        )

    def read_bytes(self, rel_path: str) -> bytes:
        from huggingface_hub import hf_hub_download

        clean = rel_path.lstrip("/").replace("\\", "/")
        local = hf_hub_download(
            repo_id=self.repo_id,
            filename=clean,
            repo_type="dataset",
            token=self.token,
            local_dir=str(self.cache_dir),
        )
        return Path(local).read_bytes()

    def upload_directory(self, local_dir: str | Path, *, private: bool = True, commit_message: str = "Sync data lake") -> None:
        self.api.create_repo(self.repo_id, repo_type="dataset", private=private, exist_ok=True)
        self.api.upload_folder(
            folder_path=str(local_dir),
            repo_id=self.repo_id,
            repo_type="dataset",
            commit_message=commit_message,
            ignore_patterns=["dataset-metadata.json", "*.tmp"],
        )


class S3LakeStorage(LakeStorage):
    """Optional S3-compatible mirror (`s3://<bucket>/<prefix>`) for Backblaze B2 / R2 / AWS S3."""

    backend_name = "s3"

    def __init__(
        self,
        bucket: str,
        prefix: str = "",
        *,
        endpoint_url: str | None = None,
        cache_dir: str | Path | None = None,
        client: Any = None,
    ):
        self.bucket = bucket
        self.prefix = prefix.strip("/")
        self.endpoint_url = endpoint_url or os.environ.get("S3_ENDPOINT_URL")
        self.cache_dir = Path(cache_dir) if cache_dir else Path.home() / ".cache" / "ml_lite_s3_lake" / bucket
        if client is not None:
            self.client = client
        else:
            import boto3

            self.client = boto3.client("s3", endpoint_url=self.endpoint_url)

    def _key(self, rel_path: str) -> str:
        clean = rel_path.lstrip("/").replace("\\", "/")
        return f"{self.prefix}/{clean}" if self.prefix else clean

    def exists(self, rel_path: str) -> bool:
        try:
            self.client.head_object(Bucket=self.bucket, Key=self._key(rel_path))
            return True
        except Exception:
            return False

    def write_bytes(self, rel_path: str, data: bytes, content_type: str = "application/octet-stream") -> None:
        self.client.put_object(
            Bucket=self.bucket,
            Key=self._key(rel_path),
            Body=data,
            ContentType=content_type,
        )

    def read_bytes(self, rel_path: str) -> bytes:
        cached = self.cache_dir / rel_path.lstrip("/")
        if cached.exists():
            return cached.read_bytes()
        resp = self.client.get_object(Bucket=self.bucket, Key=self._key(rel_path))
        data = resp["Body"].read()
        cached.parent.mkdir(parents=True, exist_ok=True)
        cached.write_bytes(data)
        return data

    def sync_directory(self, local_dir: str | Path, max_workers: int = 8) -> int:
        """Upload all files from local_dir into S3, skipping existing keys."""
        root = Path(local_dir)
        files = [p for p in root.rglob("*") if p.is_file() and p.name != "dataset-metadata.json"]
        uploaded = 0

        def _upload_one(path: Path) -> int:
            rel = path.relative_to(root).as_posix()
            if rel.startswith("images/") and self.exists(rel):
                return 0
            ctype = "application/octet-stream"
            if rel.endswith(".png"):
                ctype = "image/png"
            elif rel.endswith((".jpg", ".jpeg")):
                ctype = "image/jpeg"
            elif rel.endswith(".parquet"):
                ctype = "application/vnd.apache.parquet"
            elif rel.endswith(".json"):
                ctype = "application/json"
            self.write_bytes(rel, path.read_bytes(), content_type=ctype)
            return 1

        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
            for count in pool.map(_upload_one, files):
                uploaded += count
        return uploaded


def open_storage(target: str | Path, **kwargs: Any) -> LakeStorage:
    """Route a URI or local/Kaggle path to the matching LakeStorage backend."""
    raw = str(target)
    if raw.startswith("s3://"):
        without_scheme = raw[len("s3://") :]
        parts = without_scheme.split("/", 1)
        bucket = parts[0]
        prefix = parts[1] if len(parts) > 1 else ""
        return S3LakeStorage(bucket=bucket, prefix=prefix, **kwargs)
    if raw.startswith("hf://"):
        return HFLakeStorage(repo_id=raw, **kwargs)
    return LocalLakeStorage(raw)
