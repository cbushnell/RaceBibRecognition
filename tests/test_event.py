from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from bib_recognition.event import EventStore, format_status
from bib_recognition.identity import photo_key
from bib_recognition.metadata import read_keywords, update_bib_keywords


def jpeg(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new('RGB', (64, 48), 'white').save(path)
    return path


def record(path, emb_seed=0):
    rng = np.random.default_rng(emb_seed)
    return {'image_path': str(path), 'width': 64, 'height': 48, 'exif_orientation': 1,
            'faces': [{'bbox': [1, 1, 5, 5], 'confidence': 0.9, 'embedding': rng.normal(size=8).astype(np.float32)}],
            'people': [], 'bib_boxes': [], 'ocr_labels': []}


def test_upsert_relocation_and_records(tmp_path):
    ev = EventStore(tmp_path / 'race.bibevent')
    p = jpeg(tmp_path / 'A' / 'x.jpg')
    key = photo_key(p)
    assert ev.upsert(ev.resolve_key(key, p), record(p), 1) == 'new'
    assert ev.upsert(key, record(p), 2) == 'updated'

    moved = tmp_path / 'A_moved' / 'x.jpg'
    moved.parent.mkdir()
    p.rename(moved)
    assert ev.resolve_key(key, moved) == key  # old location gone -> same photo, relocated
    assert ev.upsert(key, record(moved), 3) == 'relocated'
    [(k, rec)] = ev.records()
    assert k == key and rec['image_path'] == str(moved.resolve()) and rec['photo_key'] == key
    assert rec['faces'][0]['embedding'].dtype == np.float32


def test_same_identity_two_present_photos_kept_separate(tmp_path):
    ev = EventStore(tmp_path / 'race.bibevent')
    a, b = jpeg(tmp_path / 'A' / 'x.jpg'), jpeg(tmp_path / 'B' / 'x.jpg')  # no EXIF -> same key
    ev.upsert(ev.resolve_key(photo_key(a), a), record(a), 1)
    kb = ev.resolve_key(photo_key(b), b)
    assert kb != photo_key(a)
    ev.upsert(kb, record(b), 1)
    assert len(ev.records()) == 2


def test_tag_bookkeeping_pending_and_status(tmp_path):
    ev = EventStore(tmp_path / 'race.bibevent')
    p = jpeg(tmp_path / 'A' / 'x.jpg')
    ev.register_folder(p.parent)
    key = photo_key(p)
    ev.upsert(key, record(p), 1)
    ev.set_desired(key, ['1234'])
    assert [r['key'] for r in ev.pending()] == [key]
    ev.mark_synced(key, ['1234'], ['1234'])
    assert ev.pending() == []
    st = ev.status()
    assert st['photos'] == 1 and st['tagged'] == 1 and st['folders'][0]['online']
    assert 'Photos: 1' in format_status(st)


def test_remove_folder_and_prune(tmp_path):
    ev = EventStore(tmp_path / 'race.bibevent')
    p = jpeg(tmp_path / 'A' / 'x.jpg')
    ev.register_folder(p.parent)
    ev.register_folder(tmp_path / 'gone')  # never existed -> offline and empty
    ev.upsert(photo_key(p), record(p), 1)
    assert ev.prune_folders() == [str((tmp_path / 'gone').resolve())]
    rows = ev.remove_folder(p.parent)
    assert len(rows) == 1 and ev.records() == [] and ev.folders() == []


def test_newer_schema_rejected(tmp_path):
    ev = EventStore(tmp_path / 'race.bibevent')
    ev.conn.execute("UPDATE meta SET value='999' WHERE key='schema_version'")
    ev.commit()
    ev.close()
    with pytest.raises(RuntimeError):
        EventStore(tmp_path / 'race.bibevent')


# ---------------------------------------------------------------- process_event with stubbed detection

def event_processor(records_by_dir):
    pytest.importorskip("torch")
    pytest.importorskip("easyocr")
    from bib_recognition.gallery import RunnerGallery
    from bib_recognition.memory import NullMonitor
    from bib_recognition.processor import BibRecognitionProcessor

    proc = BibRecognitionProcessor.__new__(BibRecognitionProcessor)
    proc.__dict__.update(
        monitor=NullMonitor(), stats=Counter(), min_face_confidence=0.5, min_bib_confidence=0.5,
        min_person_confidence=0.5, bib_range=None, exclude_bibs=set(), leading_zero_misread=False, use_reid=False, match_with_reid=False, max_rounds=3,
        promote_face_score=0.75, promote_body_score=0.5, use_cache=False, cache_digest='test',
        gallery=RunnerGallery(threshold=0.4))

    def detect(dirs):
        recs = [r for d in dirs for r in records_by_dir.get(str(d), [])]
        return recs, [], len(recs)

    proc.detect_directories = detect
    return proc


def face_record(path, emb, bib=None):
    rec = {'image_path': str(path), 'width': 400, 'height': 400, 'exif_orientation': 1,
           'faces': [{'bbox': [180, 50, 40, 40], 'confidence': 0.9, 'embedding': emb}],
           'people': [], 'bib_boxes': [], 'ocr_labels': []}
    if bib:
        rec['bib_boxes'] = [{'number': bib, 'original_number': bib, 'bbox': [170, 120, 60, 30],
                             'size': 60, 'confidence': 0.9}]
        rec['ocr_labels'] = [bib]
    return rec


def test_process_event_new_retags_old_and_offline_pending(tmp_path):
    emb = np.ones(8, np.float32) / np.sqrt(8)
    a = jpeg(tmp_path / 'A' / 'a.jpg')
    b = jpeg(tmp_path / 'B' / 'b.jpg')
    update_bib_keywords(a, add=['client'])  # user's keyword
    recs = {str(a.parent.resolve()): [face_record(a.resolve(), emb)],
            str(b.parent.resolve()): [face_record(b.resolve(), emb, bib='1234')]}
    proc = event_processor(recs)
    ev = EventStore(tmp_path / 'race.bibevent')

    proc.process_event(ev, [a.parent])
    assert read_keywords(a) == ['client']

    out = proc.process_event(ev, [b.parent])  # new batch: B tagged, earlier A re-tagged
    assert read_keywords(b) == ['1234'] and read_keywords(a) == ['client', '1234']
    assert out['stats']['earlier_changed'] == 1 and out['stats']['new_tagged'] == 1

    # A goes offline, B's bib is withdrawn (e.g. removed from the event) -> A's removal is pending
    a_moved = tmp_path / 'A_moved' / 'a.jpg'
    a_moved.parent.mkdir()
    a.rename(a_moved)
    from bib_recognition.processor import remove_event_folder
    remove_event_folder(ev, b.parent)
    assert read_keywords(b) == []
    out = proc.process_event(ev, [])
    assert out['stats']['pending'] == 1

    # A reappears elsewhere -> relocated, pending removal applied, user's keyword kept
    recs[str(a_moved.parent.resolve())] = [face_record(a_moved.resolve(), emb)]
    out = proc.process_event(ev, [a_moved.parent])
    assert out['stats']['relocated'] == 1 and read_keywords(a_moved) == ['client']
    assert ev.pending() == []


def test_excluded_bib_is_removed_from_stored_records_without_redetection(tmp_path):
    emb = np.ones(8, np.float32) / np.sqrt(8)
    a = jpeg(tmp_path / 'A' / 'a.jpg')
    b = jpeg(tmp_path / 'A' / 'b.jpg')
    recs = {str(a.parent.resolve()): [face_record(a.resolve(), emb, bib='2026'), face_record(b.resolve(), emb)]}
    proc = event_processor(recs)
    ev = EventStore(tmp_path / 'race.bibevent')

    proc.process_event(ev, [a.parent])
    assert read_keywords(a) == ['2026'] and read_keywords(b) == ['2026']  # the year seeded a "runner"

    proc.exclude_bibs = {'2026'}
    out = proc.process_event(ev, [])  # re-match stored records only
    assert read_keywords(a) == [] and read_keywords(b) == []
    assert out['stats']['earlier_changed'] == 2


def test_sync_crash_keeps_ownership_of_keywords_already_written(tmp_path, monkeypatch):
    import bib_recognition.processor as processor_mod

    emb = np.ones(8, np.float32) / np.sqrt(8)
    a, b = jpeg(tmp_path / 'A' / 'a.jpg'), jpeg(tmp_path / 'A' / 'b.jpg')
    recs = {str(a.parent.resolve()): [face_record(a.resolve(), emb, bib='1234'),
                                      face_record(b.resolve(), emb, bib='1234')]}
    proc = event_processor(recs)
    ev = EventStore(tmp_path / 'race.bibevent')

    calls = []

    def crash_on_second(path, add=(), remove=()):
        calls.append(path)
        if len(calls) == 2:
            raise KeyboardInterrupt  # run killed while writing the second photo
        return update_bib_keywords(path, add=add, remove=remove)

    monkeypatch.setattr(processor_mod, 'update_bib_keywords', crash_on_second)
    with pytest.raises(KeyboardInterrupt):
        proc.process_event(ev, [a.parent])
    ev.close()  # uncommitted work is lost, as when the process dies

    written = Path(calls[0])
    ev = EventStore(tmp_path / 'race.bibevent')
    owned = {Path(r['path']).name: set(r['owned']) for r in ev.photo_rows()}
    assert read_keywords(written) == ['1234']
    assert owned[written.name] == {'1234'}  # still ours, so it can be removed later
