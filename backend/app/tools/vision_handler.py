"""Base64 image validation and metadata extraction for multimodal queries."""

from __future__ import annotations

import base64
import time
from dataclasses import dataclass
from typing import Optional

_MAX_IMAGE_BYTES = 10 * 1024 * 1024  # 10 MB


@dataclass(frozen=True)
class VisionPayload:
    """Validated multimodal image payload."""

    valid: bool
    mime_type: str = "image/png"
    raw_base64: str = ""
    byte_size: int = 0
    latency_ms: float = 0.0
    error: Optional[str] = None


def _detect_mime_from_bytes(raw: bytes) -> str:
    if raw.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if raw.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if raw.startswith(b"GIF87a") or raw.startswith(b"GIF89a"):
        return "image/gif"
    if raw.startswith(b"RIFF") and raw[8:12] == b"WEBP":
        return "image/webp"
    return "image/png"


def process_image_base64(
    image_base64: str,
    image_mime_type: Optional[str] = None,
) -> VisionPayload:
    """Validate base64-encoded image or data URL and extract metadata."""
    t0 = time.perf_counter()
    cleaned = image_base64.strip()
    declared_mime: Optional[str] = image_mime_type.strip() if image_mime_type else None

    if cleaned.startswith("data:") and ";base64," in cleaned:
        header, payload = cleaned.split(";base64,", 1)
        declared_mime = header[5:] or None
        cleaned = payload.strip()

    try:
        decoded = base64.b64decode(cleaned, validate=True)
    except Exception as exc:
        return VisionPayload(
            valid=False,
            error=f"Invalid base64 image payload: {exc}",
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
        )

    if len(decoded) == 0:
        return VisionPayload(
            valid=False,
            error="Decoded image payload is empty.",
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
        )

    if len(decoded) > _MAX_IMAGE_BYTES:
        return VisionPayload(
            valid=False,
            error=f"Image exceeds maximum allowed size ({_MAX_IMAGE_BYTES} bytes).",
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
        )

    mime_type = declared_mime or _detect_mime_from_bytes(decoded)
    return VisionPayload(
        valid=True,
        mime_type=mime_type,
        raw_base64=cleaned,
        byte_size=len(decoded),
        latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
    )
