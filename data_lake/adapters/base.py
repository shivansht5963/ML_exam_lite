"""Shared base adapter, hashing, image encoding, and canonical record builder."""

from __future__ import annotations

import hashlib
import io
import json
from abc import ABC, abstractmethod
from datetime import datetime, timezone
from typing import Any, Iterator

from PIL import Image

from data_lake.schema import SCHEMA_VERSION, normalize_text, validate_ocr_record


def compute_sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def compute_dhash(image: Image.Image, hash_size: int = 8) -> str:
    """Compute a 64-bit difference hash (hex) for near-duplicate page detection."""
    gray = image.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.LANCZOS)
    pixels = list(gray.getdata())
    bits = 0
    for row in range(hash_size):
        offset = row * (hash_size + 1)
        for col in range(hash_size):
            bits = (bits << 1) | (1 if pixels[offset + col] > pixels[offset + col + 1] else 0)
    return f"{bits:0{(hash_size * hash_size) // 4}x}"


def encode_image(
    image: Image.Image,
    *,
    mode: str = "auto",
    raw_bytes: bytes | None = None,
) -> tuple[bytes, str, str]:
    """Return (image_bytes, format_name, extension) with optimal lossless/JPEG sizing."""
    rgb = image.convert("RGB")
    chosen = mode.lower()
    if chosen == "auto":
        # Preserve JPEG for large camera/scan pages to keep Kaggle bundle fast & compact;
        # use lossless PNG for smaller paragraph/answer crops.
        chosen = "jpeg" if max(rgb.size) > 1400 else "png"

    if chosen == "jpeg":
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=95, optimize=True)
        return buf.getvalue(), "JPEG", "jpg"

    if raw_bytes and chosen == "png" and image.format == "PNG":
        return raw_bytes, "PNG", "png"

    buf = io.BytesIO()
    rgb.save(buf, format="PNG", optimize=True)
    return buf.getvalue(), "PNG", "png"


def decode_image_payload(raw_val: Any) -> tuple[Image.Image, bytes | None]:
    """Decode PIL Image, HF Image struct ({bytes, path}), base64 string, or file path."""
    import base64
    from pathlib import Path

    if isinstance(raw_val, Image.Image):
        return raw_val.convert("RGB"), None

    if isinstance(raw_val, dict):
        b = raw_val.get("bytes")
        if b:
            return Image.open(io.BytesIO(b)).convert("RGB"), b
        p = raw_val.get("path")
        if p and Path(p).exists():
            raw = Path(p).read_bytes()
            return Image.open(io.BytesIO(raw)).convert("RGB"), raw

    if isinstance(raw_val, (bytes, bytearray)):
        b = bytes(raw_val)
        return Image.open(io.BytesIO(b)).convert("RGB"), b

    if isinstance(raw_val, str):
        p = Path(raw_val)
        if len(raw_val) < 512 and p.exists():
            raw = p.read_bytes()
            return Image.open(io.BytesIO(raw)).convert("RGB"), raw
        # Base64-encoded image string (e.g. gopika13/answer_scripts)
        b64 = raw_val.split(",", 1)[-1] if raw_val.startswith("data:image") else raw_val
        decoded = base64.b64decode(b64)
        return Image.open(io.BytesIO(decoded)).convert("RGB"), decoded

    raise TypeError(f"Unsupported image payload type: {type(raw_val)}")


class BaseAdapter(ABC):
    """Base class for all source dataset adapters."""

    def __init__(self, source_cfg: dict[str, Any], *, image_mode: str = "auto", storage_backend: str = "kaggle"):
        self.cfg = source_cfg
        self.image_mode = image_mode
        self.storage_backend = storage_backend

    @abstractmethod
    def iter_raw_items(self, max_samples: int = 0) -> Iterator[dict[str, Any]]:
        """Yield raw dicts containing at least image_payload, raw_text, upstream_id, upstream_split."""

    def iter_records(self, max_samples: int = 0) -> Iterator[tuple[dict[str, Any], bytes]]:
        """Yield validated (lake_record, image_bytes) pairs."""
        cap = max_samples if max_samples > 0 else int(self.cfg.get("max_samples") or 0)
        yielded = 0
        now_utc = datetime.now(timezone.utc).isoformat()
        source_slug = self.cfg["id"]
        source_dataset = self.cfg["source_dataset"]

        for item in self.iter_raw_items(max_samples=cap):
            raw_text = str(item.get("raw_text") or "")
            text = normalize_text(raw_text)
            if not text:
                continue

            min_words = int((self.cfg.get("adapter_kwargs") or {}).get("min_word_count") or 0)
            words = text.split()
            if min_words > 0 and len(words) < min_words:
                continue

            try:
                pil_img, raw_bytes = decode_image_payload(item["image_payload"])
                img_bytes, img_fmt, ext = encode_image(pil_img, mode=self.image_mode, raw_bytes=raw_bytes)
            except Exception:
                continue

            upstream_id = str(item.get("upstream_id") or f"{item.get('upstream_split', 'all')}_{yielded}")
            sample_id = hashlib.sha256(f"{source_dataset}:{upstream_id}".encode("utf-8")).hexdigest()[:24]
            sha256_hex = compute_sha256(img_bytes)
            phash_hex = compute_dhash(pil_img)
            rel_path = f"images/{source_slug}/{sample_id}.{ext}"

            rec: dict[str, Any] = {
                "sample_id": sample_id,
                "schema_version": SCHEMA_VERSION,
                "storage_backend": self.storage_backend,
                "relative_image_path": rel_path,
                "source_url": str(item.get("source_url") or self.cfg["source_url"]),
                "text": text,
                "raw_text": raw_text,
                "label_provenance": "human_verified",
                "transcription_style": self.cfg.get("transcription_style", "normalized"),
                "source_platform": self.cfg["source_platform"],
                "source_dataset": source_dataset,
                "upstream_split": str(item.get("upstream_split") or ""),
                "granularity": str(item.get("granularity") or self.cfg["granularity"]),
                "language": str(item.get("language") or self.cfg.get("language", "en")),
                "script": str(item.get("script") or self.cfg.get("script", "Latin")),
                "domain": str(item.get("domain") or self.cfg.get("domain", "notes")),
                "subject": str(item.get("subject") or self.cfg.get("subject", "general")),
                "writer_id": str(item.get("writer_id") or ""),
                "document_id": str(item.get("document_id") or f"{source_dataset}:{upstream_id}"),
                "license": str(self.cfg.get("license", "unknown")),
                "commercial_ok": bool(self.cfg.get("commercial_ok", False)),
                "redistribution_allowed": bool(self.cfg.get("redistribution_allowed", False)),
                "pii_scrubbed": bool(item.get("pii_scrubbed", True)),
                "image_format": img_fmt,
                "image_width": int(pil_img.width),
                "image_height": int(pil_img.height),
                "image_bytes": int(len(img_bytes)),
                "image_sha256": sha256_hex,
                "image_phash": phash_hex,
                "char_count": len(text),
                "word_count": len(words),
                "source_trust_tier": str(self.cfg.get("source_trust_tier", "tier2_curated")),
                "baseline_model": "",
                "baseline_cer": None,
                "baseline_wer": None,
                "label_quality": "unscored",
                "quality_flags": [],
                "ingested_at_utc": now_utc,
                "extra_metadata_json": json.dumps(item.get("extra_metadata") or {}, ensure_ascii=False),
            }

            ok, _ = validate_ocr_record(rec)
            if not ok:
                continue

            yield rec, img_bytes
            yielded += 1
            if cap > 0 and yielded >= cap:
                return
