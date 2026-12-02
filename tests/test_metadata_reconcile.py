from PIL import Image

import struct

from bib_recognition.metadata import (has_iptc_block, read_keywords, repair_iptc, update_bib_keywords,
                                      write_bib_numbers_to_metadata)


def jpeg(tmp_path):
    p = tmp_path / 'x.jpg'
    Image.new('RGB', (32, 32), 'white').save(p)
    return p


def test_only_listed_keywords_are_removed(tmp_path):
    p = jpeg(tmp_path)
    update_bib_keywords(p, add=['client-A', '1234x'])  # user's own keywords
    assert update_bib_keywords(p, add=['1234']) == (['1234'], [])
    assert update_bib_keywords(p, remove=['1234']) == ([], ['1234'])
    assert sorted(read_keywords(p)) == ['1234x', 'client-A']


def test_existing_keyword_is_not_claimed(tmp_path):
    p = jpeg(tmp_path)
    update_bib_keywords(p, add=['1234'])
    added, removed = update_bib_keywords(p, add=['1234', '55'])
    assert added == ['55'] and removed == []


def test_no_change_does_not_rewrite(tmp_path):
    p = jpeg(tmp_path)
    before = p.stat().st_mtime_ns
    assert update_bib_keywords(p, add=[], remove=['9']) == ([], [])
    assert p.stat().st_mtime_ns == before


def test_append_mode_no_longer_duplicates_bytes_and_str(tmp_path):
    p = jpeg(tmp_path)
    write_bib_numbers_to_metadata(p, ['1234'])
    write_bib_numbers_to_metadata(p, ['1234', '99'])
    assert read_keywords(p) == ['1234', '99']


def _app13(resources):
    """APP13 segment holding Photoshop image resources [(id, data), ...]."""
    body = b'Photoshop 3.0\x00'
    for rid, data in resources:
        body += b'8BIM' + struct.pack('>H', rid) + b'\x00\x00' + struct.pack('>I', len(data)) + data
        body += b'\x00' * (len(data) % 2)
    return b'\xff\xed' + struct.pack('>H', len(body) + 2) + body


def _with_app13(path, segment):
    raw = path.read_bytes()
    path.write_bytes(raw[:2] + segment + raw[2:])


def test_thumbnail_bytes_are_not_mistaken_for_iptc(tmp_path):
    # An APP13 with only a thumbnail resource whose bytes happen to look like an IPTC dataset
    # header with a huge length: iptcinfo3's blind scan used to read it as a dataset and fail to save.
    # The bogus length runs past the APP13 segment into the next one, as it did in real photos.
    p = jpeg(tmp_path)
    fake = b'\x01' * 40 + b'\x1c\x02\xe4\xff\xf0' + bytes(range(256)) * 100
    icc = bytes(range(256)) * 250
    _with_app13(p, _app13([(0x040C, fake)]) + b'\xff\xe2' + struct.pack('>H', len(icc) + 2) + icc)
    assert not has_iptc_block(p)
    assert read_keywords(p) == []
    assert update_bib_keywords(p, add=['3437']) == (['3437'], [])
    assert has_iptc_block(p) and read_keywords(p) == ['3437']


def test_junk_dataset_is_repaired_and_keywords_kept(tmp_path):
    p = jpeg(tmp_path)
    junk = bytes(range(128, 256)) * 40  # 5 KB of non-text bytes in the caption field (2:120)
    iptc = b'\x1c\x02\x00\x00\x02\x00\x04' + b'\x1c\x02\x19\x00\x041234'
    iptc += b'\x1c\x02\x78' + struct.pack('>H', len(junk)) + junk
    _with_app13(p, _app13([(0x0404, iptc)]))
    assert repair_iptc(p) is True
    assert read_keywords(p) == ['1234'] and b'\x80\x81\x82' not in p.read_bytes()
    assert repair_iptc(p) is False


def test_long_text_caption_is_not_treated_as_junk(tmp_path):
    p = jpeg(tmp_path)
    caption = ('A long caption. ' * 200).encode()
    iptc = b'\x1c\x02\x00\x00\x02\x00\x04' + b'\x1c\x02\x78' + struct.pack('>H', len(caption)) + caption
    _with_app13(p, _app13([(0x0404, iptc)]))
    assert repair_iptc(p) is False
    update_bib_keywords(p, add=['1234'])
    assert caption in p.read_bytes()


def test_refinement_never_shortens_or_zero_pads_a_reading():
    import pytest
    pytest.importorskip("easyocr")
    from bib_recognition.ocr import is_degraded_reading
    assert is_degraded_reading('857', '3857') and is_degraded_reading('0857', '3857')
    assert not is_degraded_reading('3857', '385') and not is_degraded_reading('3887', '3857')
    assert not is_degraded_reading('057', '057')
