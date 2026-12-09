"""Shared validation for uploaded images and enrollment names.

read_image_upload() enforces, in order, before any byte reaches a model:
  1. size    : read in chunks, stop at max_upload_bytes + 1           -> 413
  2. type    : declared Content-Type in allowed_image_types; a missing type or
               application/octet-stream only if the bytes sniff as JPEG/PNG/WEBP -> 415
  3. pixels  : header-only PIL read (no full decode); any side > max_image_side,
               or a decompression bomb                                  -> 400
Bytes PIL cannot identify are passed on: the pipeline's decoder rejects them as
"invalid image" (400), which keeps the existing per-image enrollment rejections.
"""
from __future__ import annotations

import io
import unicodedata
import warnings

from fastapi import HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError

from app.config import settings

CHUNK = 64 * 1024
_UNTYPED = {"", "application/octet-stream"}


def sniff_image_type(data: bytes) -> str | None:
    """Content type from the magic number, for the formats we accept."""
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return None


def human_bytes(n: int) -> str:
    mb = 1024 * 1024
    return f"{n // mb} MB" if n >= mb and n % mb == 0 else f"{n} bytes"


def _label(f: UploadFile, what: str) -> str:
    return f"{what} '{f.filename}'" if f.filename else what


async def read_image_upload(f: UploadFile, what: str = "image") -> bytes:
    """Read and validate one uploaded image. `what` names it in error messages ("frame 3")."""
    label = _label(f, what)
    cap = settings.max_upload_bytes
    buf = bytearray()
    while True:
        chunk = await f.read(CHUNK)
        if not chunk:
            break
        buf += chunk
        if len(buf) > cap:
            raise HTTPException(413, f"{label} is larger than the {human_bytes(cap)} limit")
    data = bytes(buf)

    declared = (f.content_type or "").split(";")[0].strip().lower()
    allowed = settings.allowed_image_types
    if declared in _UNTYPED:
        if sniff_image_type(data) is None:
            raise HTTPException(
                415, f"{label} has no content type and is not a JPEG, PNG or WEBP image"
            )
    elif declared not in allowed:
        raise HTTPException(
            415, f"{label} has unsupported type '{declared}'; use JPEG, PNG or WEBP"
        )

    check_image_dimensions(data, label)
    return data


def check_image_dimensions(data: bytes, label: str = "image") -> None:
    side = settings.max_image_side
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(data)) as im:  # lazy: reads the header only
                w, h = im.size
    except Image.DecompressionBombError:
        raise HTTPException(400, f"{label} is too large (max {side} px per side)")
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError):
        return  # not decodable here; the pipeline returns "invalid image"
    if w > side or h > side:
        raise HTTPException(400, f"{label} is {w}x{h} px; max {side} px per side")


def clean_name(raw: str) -> str:
    """Strip; 1..max_name_len chars; no control/format characters (newline, NUL, RTL marks...)."""
    name = raw.strip()
    if not name:
        raise HTTPException(400, "name must not be empty")
    n = settings.max_name_len
    if len(name) > n:
        raise HTTPException(400, f"name must be at most {n} characters (got {len(name)})")
    if any(unicodedata.category(ch) in {"Cc", "Cf"} for ch in name):
        raise HTTPException(400, "name must not contain control characters")
    return name
