from bib_recognition.association import associate_people_with_bibs, match_faces_to_people

W, H = 2000, 1500


def face(x, y, s=60, c=0.9):
    return {'bbox': [x, y, s, s], 'confidence': c, 'embedding': [1.0]}


def person(x, y, w=300, h=900, c=0.9):
    return {'bbox': [x, y, w, h], 'confidence': c, 'embedding': [1.0]}


def bib(number, x, y, w=120, h=60, c=0.9):
    return {'number': number, 'bbox': [x, y, w, h], 'size': max(w, h), 'confidence': c}


def run(faces, people, bibs, **kw):
    return associate_people_with_bibs(faces, people, bibs, W, H, min_face_confidence=0.5,
                                      min_bib_confidence=0.5, min_person_confidence=0.5, verbose=False, **kw)


def test_face_assigned_to_enclosing_person():
    assert match_faces_to_people([face(220, 120)], [person(100, 100), person(900, 100)]) == {0: 0}


def test_bib_on_torso_of_faceless_person():
    # Runner seen from behind/turned away: no face, bib in torso band.
    recs = run([], [person(100, 100)], [bib('3456', 190, 450)])
    assert len(recs) == 1
    r = recs[0]
    assert r['face'] is None and r['bib_number'] == '3456'
    assert r['confidence']['association_source'] == 'torso'
    assert r['confidence']['is_confident']


def test_each_bib_assigned_once_to_closest_torso():
    people = [person(100, 100), person(500, 100)]
    recs = run([], people, [bib('1', 190, 450), bib('2', 590, 450)])
    assert {r['bib_number'] for r in recs} == {'1', '2'}
    assert recs[0]['bib_number'] == '1'


def test_face_proximity_fallback_without_person():
    recs = run([face(500, 300)], [], [bib('77', 470, 500)])
    assert recs[0]['bib_number'] == '77'
    assert recs[0]['confidence']['association_source'] == 'face_proximity'


def test_bib_outside_torso_band_not_assigned_to_person():
    recs = run([], [person(100, 100)], [bib('9', 190, 950)])  # near the feet
    assert recs[0]['bib_number'] is None


def test_low_confidence_bib_ignored():
    recs = run([], [person(100, 100)], [bib('5', 190, 450, c=0.2)])
    assert recs[0]['bib_number'] is None


def test_face_and_person_merge_into_one_record():
    recs = run([face(220, 120)], [person(100, 100)], [bib('11', 190, 450)])
    assert len(recs) == 1
    assert recs[0]['face'] is not None and recs[0]['person'] is not None
    assert recs[0]['confidence']['has_face']
