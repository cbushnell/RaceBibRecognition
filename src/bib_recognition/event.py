"""
Event store: everything needed to keep matching a race's photos as new batches arrive.

One sqlite file per event (e.g. races/turkey-trot-2025.bibevent) holds, for every photo ever
added: its detection record (boxes, OCR text, float32 embeddings -- never pixels), where it was
last seen, and the tag bookkeeping used to update its IPTC keywords safely:

    desired_tags  what the latest whole-event match says the photo should be tagged with
    synced_tags   the desired tags as of the last successful write to the file
    owned_tags    keywords the pipeline actually added (and therefore may remove later);
                  keywords that were already on the photo are never owned

A photo is *pending* when desired_tags != synced_tags, typically because its folder is offline.
Photos are identified by identity.photo_key, so moved folders are recognised and relinked.
"""

import json
import sqlite3
import time
from datetime import datetime
from pathlib import Path

from .cache import deserialize_record, serialize_record
from .identity import folder_suffix, photo_key

SCHEMA_VERSION = 1


def _now():
    return datetime.now().isoformat(timespec="seconds")


def _tags(text):
    return sorted(json.loads(text)) if text else []


class EventStore:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.path)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript("""
            CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
            CREATE TABLE IF NOT EXISTS folders (path TEXT PRIMARY KEY, added_at TEXT, last_seen_at TEXT);
            CREATE TABLE IF NOT EXISTS photos (
                photo_key TEXT PRIMARY KEY, folder TEXT, filename TEXT,
                record_json TEXT, embeddings BLOB,
                desired_tags TEXT DEFAULT '[]', synced_tags TEXT DEFAULT '[]', owned_tags TEXT DEFAULT '[]',
                added_run INTEGER, updated_run INTEGER);
            CREATE TABLE IF NOT EXISTS runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT, started TEXT, finished TEXT,
                folders TEXT, settings TEXT, stats TEXT);
        """)
        version = self.conn.execute("SELECT value FROM meta WHERE key='schema_version'").fetchone()
        if version is None:
            self.conn.executemany("INSERT INTO meta VALUES (?, ?)",
                                  [("schema_version", str(SCHEMA_VERSION)), ("created", _now())])
        elif int(version[0]) > SCHEMA_VERSION:
            raise RuntimeError(f"{self.path} was created by a newer version (schema {version[0]})")
        self.conn.commit()

    def close(self):
        self.conn.close()

    def commit(self):
        self.conn.commit()

    # ------------------------------------------------------------------ folders

    def register_folder(self, folder):
        folder = str(Path(folder).resolve())
        self.conn.execute(
            "INSERT INTO folders VALUES (?, ?, ?) ON CONFLICT(path) DO UPDATE SET last_seen_at=excluded.last_seen_at",
            (folder, _now(), _now()))

    def prune_folders(self):
        """Drop folders that no longer hold any photo and are offline (e.g. after a relocation)."""
        gone = [f["path"] for f in self.folders() if f["photos"] == 0 and not f["online"]]
        self.conn.executemany("DELETE FROM folders WHERE path = ?", [(g,) for g in gone])
        return gone

    def folders(self):
        rows = self.conn.execute(
            "SELECT f.path, f.added_at, f.last_seen_at, COUNT(p.photo_key) AS photos "
            "FROM folders f LEFT JOIN photos p ON p.folder = f.path GROUP BY f.path ORDER BY f.added_at").fetchall()
        return [{**dict(r), "online": Path(r["path"]).is_dir()} for r in rows]

    # ------------------------------------------------------------------ photos

    def get(self, key):
        return self.conn.execute("SELECT * FROM photos WHERE photo_key = ?", (key,)).fetchone()

    def resolve_key(self, key, path):
        """
        Return the key to store `path` under. If another, still-present photo already owns `key`
        (e.g. two cameras with identical filenames and no EXIF), add a folder suffix; if the
        previous location no longer holds that photo, it is the same photo, moved.
        """
        path = Path(path).resolve()
        row = self.get(key)
        if row is None:
            return key
        old = Path(row["folder"]) / row["filename"]
        if old == path:
            return key
        try:
            same_photo_elsewhere = old.exists() and photo_key(old) == key
        except Exception:
            same_photo_elsewhere = False
        if same_photo_elsewhere:
            suffixed = f"{key}-{folder_suffix(path.parent)}"
            print(f"  Warning: {path.name} has the same identity as {old}; keeping both as separate photos")
            return suffixed
        return key

    def upsert(self, key, record, run_id):
        """Store a detection record. Returns 'new', 'relocated' or 'updated'."""
        path = Path(record["image_path"]).resolve()
        text, blob = serialize_record(record)
        row = self.get(key)
        if row is None:
            self.conn.execute(
                "INSERT INTO photos (photo_key, folder, filename, record_json, embeddings, added_run, updated_run) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)", (key, str(path.parent), path.name, text, blob, run_id, run_id))
            return "new"
        status = "relocated" if (Path(row["folder"]) / row["filename"]) != path else "updated"
        self.conn.execute(
            "UPDATE photos SET folder=?, filename=?, record_json=?, embeddings=?, updated_run=? WHERE photo_key=?",
            (str(path.parent), path.name, text, blob, run_id, key))
        return status

    def records(self):
        """All photos as (photo_key, record) with record['image_path'] at the last known location."""
        out = []
        for r in self.conn.execute("SELECT photo_key, folder, filename, record_json, embeddings FROM photos "
                                   "ORDER BY folder, filename"):
            record = deserialize_record(r["record_json"], r["embeddings"], Path(r["folder"]) / r["filename"])
            record["photo_key"] = r["photo_key"]
            out.append((r["photo_key"], record))
        return out

    def photo_rows(self):
        return [self._row(r) for r in self.conn.execute(
            "SELECT photo_key, folder, filename, desired_tags, synced_tags, owned_tags, added_run, updated_run "
            "FROM photos ORDER BY folder, filename")]

    @staticmethod
    def _row(r):
        return {
            "key": r["photo_key"],
            "path": str(Path(r["folder"]) / r["filename"]),
            "folder": r["folder"],
            "filename": r["filename"],
            "desired": _tags(r["desired_tags"]),
            "synced": _tags(r["synced_tags"]),
            "owned": _tags(r["owned_tags"]),
            "added_run": r["added_run"],
            "updated_run": r["updated_run"],
        }

    def set_desired(self, key, bibs):
        self.conn.execute("UPDATE photos SET desired_tags=? WHERE photo_key=?", (json.dumps(sorted(set(bibs))), key))

    def mark_synced(self, key, synced, owned):
        self.conn.execute("UPDATE photos SET synced_tags=?, owned_tags=? WHERE photo_key=?",
                          (json.dumps(sorted(set(synced))), json.dumps(sorted(set(owned))), key))

    def pending(self):
        """Photos whose desired tags have not been written yet."""
        return [r for r in self.photo_rows() if r["desired"] != r["synced"]]

    def remove_folder(self, folder):
        """Forget a folder and its photos. Returns the removed photo rows (for keyword cleanup)."""
        folder = str(Path(folder).resolve())
        rows = [r for r in self.photo_rows() if r["folder"] == folder]
        self.conn.execute("DELETE FROM photos WHERE folder = ?", (folder,))
        self.conn.execute("DELETE FROM folders WHERE path = ?", (folder,))
        return rows

    # ------------------------------------------------------------------ runs

    def start_run(self, folders, settings):
        cur = self.conn.execute("INSERT INTO runs (started, folders, settings) VALUES (?, ?, ?)",
                                (_now(), json.dumps([str(f) for f in folders]), json.dumps(settings, default=str)))
        self.conn.commit()
        return cur.lastrowid

    def finish_run(self, run_id, stats):
        self.conn.execute("UPDATE runs SET finished=?, stats=? WHERE id=?",
                          (_now(), json.dumps(stats, default=str), run_id))
        self.conn.commit()

    def runs(self, limit=5):
        rows = self.conn.execute("SELECT * FROM runs ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        return [{**dict(r), "folders": json.loads(r["folders"] or "[]"),
                 "stats": json.loads(r["stats"] or "{}")} for r in rows]

    def status(self):
        rows = self.photo_rows()
        pending = [r for r in rows if r["desired"] != r["synced"]]
        return {
            "path": str(self.path),
            "folders": self.folders(),
            "photos": len(rows),
            "tagged": sum(1 for r in rows if r["desired"]),
            "pending": len(pending),
            "pending_offline": sum(1 for r in pending if not Path(r["path"]).exists()),
            "runs": self.runs(),
        }


def format_status(status):
    lines = [f"Event: {status['path']}",
             f"Photos: {status['photos']}  tagged: {status['tagged']}  "
             f"pending updates: {status['pending']} ({status['pending_offline']} offline)",
             "Folders:"]
    for f in status["folders"]:
        lines.append(f"  [{'online ' if f['online'] else 'OFFLINE'}] {f['path']} ({f['photos']} photos)")
    if status["runs"]:
        lines.append("Recent runs:")
        for r in status["runs"]:
            s = r["stats"]
            lines.append(f"  #{r['id']} {r['started']}  new {s.get('new', 0)}, relocated {s.get('relocated', 0)}, "
                         f"updated earlier {s.get('earlier_changed', 0)}, pending {s.get('pending', 0)}")
    return "\n".join(lines)
