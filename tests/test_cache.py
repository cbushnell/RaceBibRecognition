import os

import numpy as np

from bib_recognition.cache import DetectionCache, config_hash, deserialize_record, serialize_record


def record(path):
    rng = np.random.default_rng(0)
    return {
        'image_path': str(path), 'width': 640, 'height': 480, 'exif_orientation': 1,
        'faces': [{'bbox': [1, 2, 3, 4], 'confidence': 0.9, 'embedding': rng.normal(size=512).astype(np.float32)}],
        'people': [{'bbox': [0, 0, 100, 300], 'confidence': 0.8, 'embedding': rng.normal(size=512).astype(np.float32)},
                   {'bbox': [5, 5, 10, 10], 'confidence': 0.4, 'embedding': None}],
        'bib_boxes': [{'number': '1234', 'original_number': '1284', 'bbox': [10, 20, 30, 15],
                       'size': 30, 'confidence': np.float64(0.77)}],
        'ocr_labels': ['1284'],
    }


def make_image(tmp_path, name='a.jpg'):
    p = tmp_path / name
    p.write_bytes(b'fake image bytes')
    return p


def test_serialize_round_trip_preserves_embeddings(tmp_path):
    rec = record(tmp_path / 'a.jpg')
    text, blob = serialize_record(rec)
    back = deserialize_record(text, blob, rec['image_path'])
    assert back['faces'][0]['embedding'].dtype == np.float32
    np.testing.assert_array_equal(back['faces'][0]['embedding'], rec['faces'][0]['embedding'])
    np.testing.assert_array_equal(back['people'][0]['embedding'], rec['people'][0]['embedding'])
    assert back['people'][1]['embedding'] is None
    assert back['bib_boxes'] == [{**rec['bib_boxes'][0], 'confidence': 0.77}]
    assert back['image_path'] == rec['image_path'] and back['ocr_labels'] == ['1284']


def test_cache_hit_and_invalidation(tmp_path):
    img = make_image(tmp_path)
    cache = DetectionCache(tmp_path, config_hash(x=1))
    assert cache.get(img) is None
    cache.put(img, record(img))
    assert cache.get(img)['width'] == 640
    cache.close()

    # Different detection config -> miss
    other = DetectionCache(tmp_path, config_hash(x=2))
    assert other.get(img) is None
    other.close()

    # File changed -> miss
    cache = DetectionCache(tmp_path, config_hash(x=1))
    img.write_bytes(b'different, longer image bytes')
    assert cache.get(img) is None


def test_touch_keeps_entry_valid_after_our_own_rewrite(tmp_path):
    img = make_image(tmp_path)
    cache = DetectionCache(tmp_path, config_hash(x=1))
    cache.put(img, record(img))
    img.write_bytes(b'fake image bytes + IPTC keywords')  # e.g. metadata written
    os.utime(img, ns=(1, 2))
    assert cache.get(img) is None
    cache.touch(img)
    assert cache.get(img) is not None


def test_cache_persists_across_instances_for_resume(tmp_path):
    a, b = make_image(tmp_path, 'a.jpg'), make_image(tmp_path, 'b.jpg')
    digest = config_hash(x=1)
    first = DetectionCache(tmp_path, digest)
    first.put(a, record(a))
    first.close()  # e.g. run interrupted before b
    second = DetectionCache(tmp_path, digest)
    assert second.get(a) is not None and second.get(b) is None
    assert len(second) == 1


def test_clear_and_readonly_folder(tmp_path):
    DetectionCache(tmp_path, 'd').close()
    assert DetectionCache.clear(tmp_path)
    assert not (tmp_path / '.bibcache').exists()
    assert DetectionCache.open(tmp_path / 'does-not-exist', 'd') is None


def test_config_hash_is_order_independent():
    assert config_hash(a=1, b=[1, 2]) == config_hash(b=[1, 2], a=1)
    assert config_hash(a=1) != config_hash(a=2)
