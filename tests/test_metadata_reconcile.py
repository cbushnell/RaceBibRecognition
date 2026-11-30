from PIL import Image

from bib_recognition.metadata import read_keywords, update_bib_keywords, write_bib_numbers_to_metadata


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
