import numpy as np

from bib_recognition.gallery import RunnerGallery
from bib_recognition.matching import run_match_rounds

DIM = 32


def unit(seed, near=None, noise=0.0):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=DIM) if near is None else np.asarray(near) + noise * rng.normal(size=DIM)
    return (v / np.linalg.norm(v)).astype(np.float32)


def runner(face=None, body=None, bib=None):
    return {'face': {'embedding': face} if face is not None else None,
            'person': {'embedding': body} if body is not None else None,
            'bib_number': bib, 'confidence': {'bib_ocr': 0.9}}


def axis_mix(a, b):
    """normalize(e0 * a + e1 * b): controlled distances in a 2-D subspace."""
    v = np.zeros(DIM, np.float32)
    v[0], v[1] = a, b
    return v / np.linalg.norm(v)


def face_chain():
    """
    C: face F + body X, bib 500 visible
    B: face close to F, body Y (new view)  -> face match in round 1; promotes face + body Y
    A: no face, body close to Y only       -> reachable only through B's promoted body
    """
    face = unit(2)
    c = runner(face=face, body=unit(1), bib='500')
    b = runner(face=unit(11, face, 0.05), body=unit(20))
    a = runner(body=unit(21, unit(20), 0.02))
    g = RunnerGallery(threshold=0.4, body_threshold=0.3)
    g.add_associations([c])
    return g, a, b, c


def body_chain():
    """
    Faceless chain: C (bib) -- B (cos dist ~0.11 to C) -- A (dist ~0.15 to B, ~0.47 to C).
    """
    c = runner(body=axis_mix(1, 0), bib='700')
    b = runner(body=axis_mix(1, 0.5))
    a = runner(body=axis_mix(1, 1.6))
    g = RunnerGallery(threshold=0.4, body_threshold=0.3)
    g.add_associations([c])
    return g, a, b, c


def test_face_chain_resolves_in_round_two():
    g, a, b, c = face_chain()
    stats = run_match_rounds([a, b, c], g, max_rounds=3, log=None)
    assert (b['bib_number'], b['match_source'], b['match_round']) == ('500', 'face', 1)
    assert (a['bib_number'], a['match_source'], a['match_round']) == ('500', 'body', 2)
    assert stats['total'] == 2 and [r['round'] for r in stats['rounds']] == [1, 2]


def test_body_chain_resolves_when_body_match_is_strong():
    g, a, b, c = body_chain()
    run_match_rounds([a, b, c], g, max_rounds=3, log=None)
    assert (b['bib_number'], b['match_round']) == ('700', 1)
    assert (a['bib_number'], a['match_round']) == ('700', 2)


def test_single_round_matches_old_behaviour():
    g, a, b, c = face_chain()
    stats = run_match_rounds([a, b, c], g, max_rounds=1, log=None)
    assert b['bib_number'] == '500' and a['bib_number'] is None
    assert stats['total'] == 1


def test_weak_body_match_is_not_promoted():
    g, a, b, c = body_chain()
    stats = run_match_rounds([a, b, c], g, max_rounds=3, promote_body=0.1, log=None)
    assert b['bib_number'] == '700'
    assert a['bib_number'] is None  # B matched, but too weakly to seed round 2
    assert stats['rounds'][0]['promoted'] == 0 and len(stats['rounds']) == 1


def test_promotion_never_relabels_ocr_bib():
    face = unit(3)
    g = RunnerGallery()
    g.add_associations([runner(face=face, bib='100')])
    # A retroactive match promoted with no OCR confidence must not displace bib 100
    g.add_runner(['100'], [unit(4, face, 0.01)], None, [None])
    g.add_runner(['999'], [unit(5, face, 0.01)], None, [None])  # promoted under another bib
    assert set(g.gallery) == {'100'}


def test_no_known_runners_is_a_noop():
    g = RunnerGallery()
    r = runner(face=unit(1))
    assert run_match_rounds([r], g, log=None) == {'rounds': [], 'by_source': {}, 'total': 0}
    assert r['bib_number'] is None
