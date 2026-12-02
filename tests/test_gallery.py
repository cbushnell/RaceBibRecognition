import numpy as np
import pytest

from bib_recognition.gallery import RunnerGallery

DIM = 16


def unit(seed, noise_of=None, noise=0.0):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=DIM) if noise_of is None else np.asarray(noise_of) + noise * rng.normal(size=DIM)
    return (v / np.linalg.norm(v)).tolist()


def conf(ocr=0.9):
    return {'bib_ocr': ocr, 'bib_size': 50, 'face': 0.9}


@pytest.fixture
def gallery():
    g = RunnerGallery(threshold=0.4, body_threshold=0.3)
    # Runner 100: face A + body A; runner 200: face B + body B
    g.face_a, g.body_a = unit(1), unit(2)
    g.face_b, g.body_b = unit(3), unit(4)
    g.add_runner(['100', '200'], [g.face_a, g.face_b], [conf(), conf()], [g.body_a, g.body_b])
    return g


def test_face_only_match(gallery):
    bib, score, source = gallery.identify_runner_fused([unit(9, gallery.face_a, 0.05)], [None])[0]
    assert (bib, source) == ('100', 'face')
    assert score < 1


def test_body_fallback_when_no_face(gallery):
    bib, _, source = gallery.identify_runner_fused([None], [unit(9, gallery.body_b, 0.05)])[0]
    assert (bib, source) == ('200', 'body')


def test_body_fallback_when_face_match_too_weak(gallery):
    weak_face = unit(42)  # unrelated face -> above threshold
    bib, _, source = gallery.identify_runner_fused([weak_face], [unit(9, gallery.body_a, 0.05)])[0]
    assert (bib, source) == ('100', 'body')


def test_fused_when_both_agree(gallery):
    face = unit(9, gallery.face_a, 0.1)
    body = unit(10, gallery.body_a, 0.1)
    fused_bib, fused_score, source = gallery.identify_runner_fused([face], [body])[0]
    _, face_score, _ = gallery.identify_runner_fused([face], [None])[0]
    assert (fused_bib, source) == ('100', 'fused')
    assert fused_score <= face_score


def test_conflict_picks_lower_normalized_distance(gallery):
    face = unit(9, gallery.face_a, 0.01)   # very close face match to 100
    body = unit(10, gallery.body_b, 0.15)  # looser body match to 200
    bib, _, source = gallery.identify_runner_fused([face], [body])[0]
    assert (bib, source) == ('100', 'face')


def test_no_match(gallery):
    assert gallery.identify_runner_fused([unit(50)], [unit(51)])[0] == (None, float('inf'), None)


def test_ambiguous_body_rejected():
    g = RunnerGallery(body_threshold=0.3, body_ratio=0.9)
    base = unit(7)
    g.add_runner(['1', '2'], [None, None], [conf(), conf()], [unit(8, base, 0.02), unit(9, base, 0.02)])
    bib, _, _ = g.identify_runner_fused([None], [base])[0]
    assert bib is None  # two bibs look equally similar -> refuse to guess


def test_body_only_runner_counts_and_lookalike_body_keeps_both_bibs():
    g = RunnerGallery()
    body = unit(1)
    g.add_runner('300', None, conf(0.6), body_embedding=body)
    assert g.get_runner_count() == 1
    # A different bib with a near-identical body must NOT relabel runner 300.
    g.add_runner('301', None, conf(0.99), body_embedding=unit(2, body, 0.01))
    assert set(g.body_gallery) == {'300', '301'}


@pytest.mark.parametrize('first, second', [(0.5, 0.9), (0.9, 0.5)])
def test_lookalike_face_appends_and_never_removes_a_read_bib(first, second):
    g = RunnerGallery()
    face = unit(1)
    lookalike = unit(2, face, 0.01)
    g.add_runner('123', face, conf(first))
    g.add_runner('128', lookalike, conf(second))
    assert set(g.gallery) == {'123', '128'}
    assert g.get_runner_count() == 2
    assert g.bib_confidence['123']['confidence'] == first
    assert g.bib_confidence['128']['confidence'] == second
    # Each read view is still matched to its own bib.
    assert g.identify_runner(face)[0] == '123'
    assert g.identify_runner(lookalike)[0] == '128'


def test_identify_runner_face_api_unchanged(gallery):
    assert gallery.identify_runner(unit(9, gallery.face_b, 0.05))[0] == '200'
    assert gallery.identify_runner(None) == (None, float('inf'))
    results = gallery.identify_runner([gallery.face_a, None])
    assert results[0][0] == '100' and results[1] == (None, float('inf'))


def test_unknown_runners_cluster_by_body_when_no_face():
    g = RunnerGallery()
    body = unit(1)
    first = g.add_unknown_runner(None, body)
    second = g.add_unknown_runner(None, unit(2, body, 0.01))
    assert first == second and first.startswith('UNKNOWN_')
    assert g.get_unknown_runner_count() == 1


def test_add_associations_handles_body_only_records():
    g = RunnerGallery()
    records = [
        {'face': None, 'person': {'embedding': unit(1)}, 'bib_number': '42', 'confidence': conf()},
        {'face': None, 'person': {'embedding': unit(2)}, 'bib_number': None, 'confidence': {}},
    ]
    g.add_associations(records)
    assert g.get_runner_count() == 1
    assert g.get_unknown_runner_count() == 1


def _near_tie(bibs, length_tiebreak=True):
    g = RunnerGallery(body_threshold=0.3, body_ratio=0.9, length_tiebreak=length_tiebreak)
    base = unit(7)
    g.add_runner(list(bibs), [None] * len(bibs), [conf()] * len(bibs),
                 [unit(8 + i, base, 0.02) for i in range(len(bibs))])
    return g.identify_runner_fused([None], [base])[0]


def test_near_tie_prefers_strictly_longer_bib():
    bib, score, source = _near_tie(['7', '3827'])
    assert bib == '3827' and source == 'body' and score < 1.0


def test_near_tie_between_equal_length_bibs_is_still_rejected():
    assert _near_tie(['3826', '3827'])[0] is None          # e.g. teammates in identical shirts
    g = RunnerGallery(body_threshold=0.3, body_ratio=0.9)
    base, shirt = unit(7), unit(8, unit(7), 0.02)
    g.add_runner(['7', '3826', '3827'], [None] * 3, [conf()] * 3, [unit(9, base, 0.02), shirt, shirt])
    assert g.identify_runner_fused([None], [base])[0][0] is None  # longest is not unique


def test_length_tiebreak_can_be_turned_off():
    assert _near_tie(['7', '3827'], length_tiebreak=False)[0] is None


def test_clearly_closer_short_bib_still_wins():
    g = RunnerGallery(body_threshold=0.3, body_ratio=0.9)
    base = unit(7)
    g.add_runner(['7', '3827'], [None, None], [conf(), conf()], [base, unit(9, base, 0.15)])
    assert g.identify_runner_fused([None], [base])[0][0] == '7'
