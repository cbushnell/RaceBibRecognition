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


def test_body_only_runner_counts_and_relabel_uses_face_only():
    g = RunnerGallery()
    body = unit(1)
    g.add_runner('300', None, conf(0.6), body_embedding=body)
    assert g.get_runner_count() == 1
    # A different bib with a near-identical body must NOT relabel runner 300.
    g.add_runner('301', None, conf(0.99), body_embedding=unit(2, body, 0.01))
    assert set(g.body_gallery) == {'300', '301'}


def test_face_relabel_prefers_higher_ocr_confidence():
    g = RunnerGallery()
    face = unit(1)
    g.add_runner('123', face, conf(0.5))
    g.add_runner('128', unit(2, face, 0.01), conf(0.9))
    assert set(g.gallery) == {'128'}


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
