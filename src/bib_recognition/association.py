"""
Associate faces, people (body boxes) and bib numbers within a single image.

Produces one "runner record" per detected runner:
    {
        'face':   {'bbox', 'confidence', 'embedding'} or None,
        'person': {'bbox', 'confidence', 'embedding'} or None,
        'bib_number': str or None,
        'bib_bbox': [x, y, w, h] or None,
        'match_distance': float or None,     # normalized association cost (lower is better)
        'confidence': {
            'face', 'person', 'has_face', 'bib_size', 'bib_ocr', 'bib_info',
            'is_confident', 'association_source',   # 'torso' | 'face_proximity' | None
        },
    }
"""

# Vertical band of a person box (fraction of its height, from the top) where a bib is worn.
TORSO_TOP = 0.15
TORSO_BOTTOM = 0.80
TORSO_CENTER = 0.45
# Faces must sit in the upper part of a person box to belong to it.
FACE_REGION_BOTTOM = 0.45


def _center(bbox):
    x, y, w, h = bbox
    return x + w / 2, y + h / 2


def _bib_confidence(bib):
    conf = bib.get('confidence', bib.get('confidence_score'))
    return 0.5 if conf is None else conf


def match_faces_to_people(faces, people):
    """
    One-to-one assignment of faces to the person box they belong to.

    Returns:
        dict face_index -> person_index
    """
    candidates = []
    for fi, face in enumerate(faces):
        fcx, fcy = _center(face['bbox'])
        for pi, person in enumerate(people):
            px, py, pw, ph = person['bbox']
            if pw <= 0 or ph <= 0:
                continue
            inside_x = px <= fcx <= px + pw
            inside_y = py <= fcy <= py + ph * FACE_REGION_BOTTOM
            if not (inside_x and inside_y):
                continue
            # Prefer the person whose head region (top-centre) is closest to the face centre.
            cost = abs(fcx - (px + pw / 2)) / pw + abs(fcy - py) / ph
            candidates.append((cost, fi, pi))

    assignment, used_people = {}, set()
    for _, fi, pi in sorted(candidates):
        if fi not in assignment and pi not in used_people:
            assignment[fi] = pi
            used_people.add(pi)
    return assignment


def _torso_cost(person_bbox, bib_center):
    px, py, pw, ph = person_bbox
    bx, by = bib_center
    if not (px <= bx <= px + pw):
        return None
    if not (py + ph * TORSO_TOP <= by <= py + ph * TORSO_BOTTOM):
        return None
    return abs(bx - (px + pw / 2)) / pw + abs(by - (py + ph * TORSO_CENTER)) / ph


def _face_proximity_cost(face_bbox, bib_bbox, image_height):
    """Original face-below-bib heuristic, normalized to [0, 1)."""
    fx, fy, fw, fh = face_bbox
    face_cx = fx + fw / 2
    face_bottom = fy + fh
    bcx, bcy = _center(bib_bbox)

    horizontal = abs(face_cx - bcx)
    vertical = bcy - face_bottom
    max_search = image_height * 0.5

    if vertical <= -fh * 0.3 or horizontal >= fw * 1.5:
        return None
    distance = horizontal * 3 + abs(vertical) * 0.5
    if distance >= max_search:
        return None
    return distance / max_search


def associate_people_with_bibs(faces, people, bib_boxes, image_width, image_height,
                               min_face_confidence=0.8, min_bib_confidence=0.6,
                               min_person_confidence=0.6, verbose=True):
    """
    Build runner records from faces, person boxes and bib detections.

    Bibs are assigned to the torso region of a person box when available, falling back to
    the face-proximity heuristic for faces without a person box. Each bib goes to at most
    one runner (greedy by association cost).
    """
    confident_faces = [f for f in faces if f['confidence'] >= min_face_confidence]
    confident_people = [p for p in people if p['confidence'] >= min_person_confidence]
    usable_bibs = [b for b in bib_boxes if _bib_confidence(b) >= min_bib_confidence]

    if verbose:
        dropped = len(faces) - len(confident_faces)
        if dropped:
            print(f"  Filtered out {dropped} low-confidence face(s)")
        print(f"  Found {len(confident_faces)} confident faces, {len(confident_people)} people "
              f"and {len(usable_bibs)}/{len(bib_boxes)} usable bib numbers")

    # Build records: face+person, person-only, face-only
    face_to_person = match_faces_to_people(confident_faces, confident_people)
    person_to_face = {pi: fi for fi, pi in face_to_person.items()}

    records = []
    for pi, person in enumerate(confident_people):
        fi = person_to_face.get(pi)
        records.append({'face': confident_faces[fi] if fi is not None else None, 'person': person})
    for fi, face in enumerate(confident_faces):
        if fi not in face_to_person:
            records.append({'face': face, 'person': None})

    # Candidate (cost, record, bib, source) pairs
    candidates = []
    for ri, rec in enumerate(records):
        for bi, bib in enumerate(usable_bibs):
            cost, source = None, None
            if rec['person'] is not None:
                cost = _torso_cost(rec['person']['bbox'], _center(bib['bbox']))
                source = 'torso'
            if cost is None and rec['face'] is not None:
                cost = _face_proximity_cost(rec['face']['bbox'], bib['bbox'], image_height)
                source = 'face_proximity'
            if cost is not None:
                candidates.append((cost, ri, bi, source))

    assigned = {}
    used_bibs = set()
    for cost, ri, bi, source in sorted(candidates, key=lambda c: c[0]):
        if ri not in assigned and bi not in used_bibs:
            assigned[ri] = (bi, cost, source)
            used_bibs.add(bi)

    for ri, rec in enumerate(records):
        face, person = rec['face'], rec['person']
        face_conf = face['confidence'] if face else None
        person_conf = person['confidence'] if person else None
        body_ok = (face_conf is not None and face_conf >= min_face_confidence) or \
                  (person_conf is not None and person_conf >= min_person_confidence)

        if ri in assigned:
            bi, cost, source = assigned[ri]
            bib = usable_bibs[bi]
            bib_conf = _bib_confidence(bib)
            rec.update({
                'bib_number': bib['number'],
                'bib_bbox': bib['bbox'],
                'match_distance': cost,
                'confidence': {
                    'face': face_conf,
                    'person': person_conf,
                    'has_face': face is not None,
                    'bib_size': bib.get('size', 0),
                    'bib_ocr': bib_conf,
                    'bib_info': bib.get('confidence_info'),
                    'is_confident': body_ok and bib_conf >= min_bib_confidence,
                    'association_source': source,
                },
            })
        else:
            rec.update({
                'bib_number': None,
                'bib_bbox': None,
                'match_distance': None,
                'confidence': {
                    'face': face_conf,
                    'person': person_conf,
                    'has_face': face is not None,
                    'bib_size': None,
                    'bib_ocr': None,
                    'bib_info': None,
                    'is_confident': False,
                    'association_source': None,
                },
            })

    return records


def associate_faces_with_bibs(faces, bib_boxes, image_width, image_height,
                              min_face_confidence=0.8, min_bib_confidence=0.6):
    """Face-only association (no person boxes); kept for backward compatibility."""
    return associate_people_with_bibs(faces, [], bib_boxes, image_width, image_height,
                                      min_face_confidence, min_bib_confidence)
