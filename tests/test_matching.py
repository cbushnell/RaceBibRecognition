import numpy as np

from bib_recognition.gallery import RunnerGallery
from bib_recognition.matching import resolve_partial_reads, run_match_rounds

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
    assert '100' in g.gallery and len(g.gallery['100']) == 2  # appended, never displaced
    assert set(g.gallery) == {'100', '999'}  # look-alike kept under its own bib (append only)


def test_no_known_runners_is_a_noop():
    g = RunnerGallery()
    r = runner(face=unit(1))
    assert run_match_rounds([r], g, log=None) == {'rounds': [], 'by_source': {}, 'total': 0}
    assert r['bib_number'] is None


def test_partial_read_of_same_runner_is_relabelled_to_full_bib():
    body = unit(1)
    full = runner(body=body, bib='3384')
    part = runner(body=unit(2, body, 0.02), bib='338')       # same runner, bib half hidden
    other = runner(body=unit(3), bib='38')                   # real short bib on someone else
    assert resolve_partial_reads([full, part, other], face_threshold=0.4, body_threshold=0.3) == 1
    assert part['bib_number'] == '3384' and part['partial_read'] == '338'
    assert other['bib_number'] == '38' and 'partial_read' not in other


def test_partial_read_relabel_picks_closest_full_bib_and_ignores_non_substrings():
    a, b = unit(4), unit(5)
    runners = [runner(face=a, bib='3109'), runner(face=b, bib='4109'),
               runner(face=unit(6, b, 0.02), bib='109'), runner(face=unit(7, a, 0.02), bib='3209')]
    assert resolve_partial_reads(runners, face_threshold=0.4, body_threshold=0.3) == 1
    assert runners[2]['bib_number'] == '4109'
    assert runners[3]['bib_number'] == '3209'  # looks like 3109 but "3209" is not part of it


def test_final_bibs_drops_relabelled_fragment():
    from bib_recognition.results import final_bibs
    result = {'ocr_labels': ['338', '77'], 'associations': [
        {'bib_number': '3384', 'partial_read': '338', 'confidence': {'is_confident': True}}]}
    assert final_bibs(result) == {'3384': 'associated', '77': 'ocr'}


def test_zero_led_reading_is_resolved_or_dropped_only_when_enabled():
    body = unit(8)
    def fresh():
        return [runner(body=body, bib='3857'), runner(body=unit(9, body, 0.02), bib='0857'),
                runner(body=unit(10), bib='057')]
    rs = fresh()
    assert resolve_partial_reads(rs, 0.4, 0.3) == 0  # off: zero-led readings are left alone
    assert [r['bib_number'] for r in rs] == ['3857', '0857', '057']

    rs = fresh()
    assert resolve_partial_reads(rs, 0.4, 0.3, leading_zero_misread=True) == 1
    assert rs[1]['bib_number'] == '3857' and rs[1]['partial_read'] == '0857'  # same length, same runner
    assert rs[2]['bib_number'] is None and rs[2]['misread'] == '057'           # no look-alike: dropped
    assert rs[2]['confidence']['is_confident'] is False


def test_zero_led_labels_are_not_tagged_when_enabled():
    from bib_recognition.results import final_bibs, without_zero_led_labels
    rec = {'ocr_labels': ['0857', '3857', '7'], 'associations': []}
    assert final_bibs(without_zero_led_labels(rec)) == {'3857': 'ocr', '7': 'ocr'}
