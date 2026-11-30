import shutil

from PIL import Image

from bib_recognition.identity import photo_key
from bib_recognition.metadata import update_bib_keywords


def jpeg(path, when='2026:11:26 08:01:02', serial='012345', exif=True):
    path.parent.mkdir(parents=True, exist_ok=True)
    kwargs = {}
    if exif:
        ex = Image.Exif()
        ex[0x010F], ex[0x0110] = 'Canon', 'EOS R5'
        ex[0x8769] = {0x9003: when, 0x9291: '45', 0xA431: serial}
        kwargs['exif'] = ex
    Image.new('RGB', (64, 48), 'white').save(path, **kwargs)
    return path


def test_key_survives_iptc_write_and_move(tmp_path):
    p = jpeg(tmp_path / 'a' / 'IMG_0001.jpg')
    key = photo_key(p)
    assert update_bib_keywords(p, add=['1234']) == (['1234'], [])
    assert photo_key(p) == key
    moved = tmp_path / 'b' / 'IMG_0001.jpg'
    moved.parent.mkdir()
    shutil.move(str(p), moved)
    assert photo_key(moved) == key


def test_key_distinguishes_cameras_and_times(tmp_path):
    a = photo_key(jpeg(tmp_path / 'a' / 'IMG_0001.jpg'))
    b = photo_key(jpeg(tmp_path / 'b' / 'IMG_0001.jpg', serial='999'))
    c = photo_key(jpeg(tmp_path / 'c' / 'IMG_0001.jpg', when='2026:11:26 09:00:00'))
    assert len({a, b, c}) == 3


def test_fallback_without_exif(tmp_path):
    a = photo_key(jpeg(tmp_path / 'a' / 'x.jpg', exif=False))
    b = photo_key(jpeg(tmp_path / 'b' / 'x.jpg', exif=False))
    assert a == b  # same name + size and no EXIF: the event store disambiguates (see test_event)
