"""
Per-folder cache of detection records, stored next to the photos in <folder>/.bibcache/.

A record holds everything the matching stages need (boxes, confidences, OCR text, float32
embeddings) but no pixels, so a cached run never decodes images again. Entries are keyed by
filename and invalidated when the file's size/mtime or the detection configuration changes.

Storage: stdlib sqlite3; JSON for the record, one float32 matrix (np.save bytes) for its
embeddings. No pickle.
"""

import hashlib
import io
import json
import os
import shutil
import sqlite3
from pathlib import Path

import numpy as np

CACHE_DIRNAME = ".bibcache"
CACHE_FILENAME = "detections.sqlite"
CACHE_VERSION = 1
EMBEDDING_GROUPS = ("faces", "people")


def config_hash(**config):
    """Stable hash of everything that changes detection output."""
    payload = json.dumps({"cache_version": CACHE_VERSION, **config}, sort_keys=True, default=str)
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def _json_default(o):
    if hasattr(o, "item"):
        return o.item()
    if hasattr(o, "tolist"):
        return o.tolist()
    raise TypeError(f"Object of type {type(o).__name__} is not JSON serializable")


def serialize_record(record):
    """Split a record into (json_text, embeddings_bytes)."""
    rows = []
    doc = dict(record)
    doc.pop("image_path", None)
    for group in EMBEDDING_GROUPS:
        items = []
        for item in record.get(group, []):
            item = dict(item)
            emb = item.pop("embedding", None)
            if emb is not None:
                item["embedding_row"] = len(rows)
                rows.append(np.asarray(emb, dtype=np.float32))
            items.append(item)
        doc[group] = items
    blob = b""
    if rows:
        buf = io.BytesIO()
        np.save(buf, np.stack(rows), allow_pickle=False)
        blob = buf.getvalue()
    return json.dumps(doc, default=_json_default), blob


def deserialize_record(text, blob, image_path):
    doc = json.loads(text)
    matrix = np.load(io.BytesIO(blob), allow_pickle=False) if blob else None
    for group in EMBEDDING_GROUPS:
        for item in doc.get(group, []):
            row = item.pop("embedding_row", None)
            item["embedding"] = matrix[row].copy() if row is not None else None
    doc["image_path"] = str(image_path)
    return doc


def _stat(path):
    st = os.stat(path)
    return st.st_size, st.st_mtime_ns


class DetectionCache:
    """Detection cache for one photo folder."""

    def __init__(self, folder, config_digest):
        self.folder = Path(folder)
        self.config_digest = config_digest
        self.dir = self.folder / CACHE_DIRNAME
        self.dir.mkdir(exist_ok=True)
        self.conn = sqlite3.connect(self.dir / CACHE_FILENAME)
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS records ("
            " filename TEXT PRIMARY KEY, size INTEGER, mtime_ns INTEGER, config_hash TEXT,"
            " record_json TEXT, embeddings BLOB)")
        self.conn.commit()

    @classmethod
    def open(cls, folder, config_digest):
        """Open the cache, or return None (with a warning) if the folder is not writable."""
        try:
            return cls(folder, config_digest)
        except (OSError, sqlite3.Error) as e:
            print(f"  Warning: detection cache disabled for {folder}: {e}")
            return None

    def get(self, image_path):
        image_path = Path(image_path)
        row = self.conn.execute(
            "SELECT size, mtime_ns, config_hash, record_json, embeddings FROM records WHERE filename = ?",
            (image_path.name,)).fetchone()
        if row is None:
            return None
        size, mtime_ns, digest, text, blob = row
        try:
            if (size, mtime_ns) != _stat(image_path) or digest != self.config_digest:
                return None
            return deserialize_record(text, blob, image_path)
        except (OSError, ValueError, KeyError):
            return None

    def put(self, image_path, record):
        image_path = Path(image_path)
        text, blob = serialize_record(record)
        size, mtime_ns = _stat(image_path)
        self.conn.execute(
            "INSERT OR REPLACE INTO records VALUES (?, ?, ?, ?, ?, ?)",
            (image_path.name, size, mtime_ns, self.config_digest, text, blob))
        self.conn.commit()

    def touch(self, image_path):
        """Re-stamp an entry after the file was rewritten by us (e.g. IPTC metadata)."""
        image_path = Path(image_path)
        size, mtime_ns = _stat(image_path)
        self.conn.execute("UPDATE records SET size = ?, mtime_ns = ? WHERE filename = ?",
                          (size, mtime_ns, image_path.name))
        self.conn.commit()

    def __len__(self):
        return self.conn.execute("SELECT COUNT(*) FROM records").fetchone()[0]

    def close(self):
        self.conn.close()

    @staticmethod
    def clear(folder):
        path = Path(folder) / CACHE_DIRNAME
        if path.is_dir():
            shutil.rmtree(path)
            return True
        return False
