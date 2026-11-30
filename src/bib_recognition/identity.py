"""
Stable photo identity that survives IPTC metadata writes and moving/renaming folders.

The key is derived from the camera's EXIF capture data (capture time, sub-second time, camera
make/model/serial) plus the filename and pixel dimensions. Writing IPTC keywords only touches the
APP13 segment and moving a file changes only its path, so the key stays the same. Only the image
header is read; pixels are never decoded.
"""

import hashlib
from pathlib import Path

from PIL import Image

EXIF_IFD = 0x8769
TAG_MAKE, TAG_MODEL = 0x010F, 0x0110
TAG_DATETIME_ORIGINAL, TAG_SUBSEC_ORIGINAL, TAG_BODY_SERIAL = 0x9003, 0x9291, 0xA431


def identity_fields(path):
    """The values the key is built from (useful for debugging collisions)."""
    path = Path(path)
    with Image.open(path) as img:
        width, height = img.size
        exif = img.getexif()
        try:
            sub = exif.get_ifd(EXIF_IFD)
        except Exception:
            sub = {}
        fields = {
            "filename": path.name,
            "width": width,
            "height": height,
            "datetime_original": sub.get(TAG_DATETIME_ORIGINAL),
            "subsec_original": sub.get(TAG_SUBSEC_ORIGINAL),
            "make": exif.get(TAG_MAKE),
            "model": exif.get(TAG_MODEL),
            "body_serial": sub.get(TAG_BODY_SERIAL),
        }
    return fields


def photo_key(path):
    """20-hex-character identity of a photo (EXIF-based, falls back to filename + size)."""
    f = identity_fields(path)
    parts = [f["filename"], f["width"], f["height"]]
    if f["datetime_original"] or f["model"] or f["body_serial"]:
        parts += [f["datetime_original"], f["subsec_original"], f["make"], f["model"], f["body_serial"]]
    text = "|".join("" if p is None else str(p).strip() for p in parts)
    return hashlib.sha1(text.encode("utf-8", "replace")).hexdigest()[:20]


def folder_suffix(folder):
    """Short, stable suffix used to separate two different photos that share a key."""
    return hashlib.sha1(str(Path(folder).resolve()).encode()).hexdigest()[:8]
