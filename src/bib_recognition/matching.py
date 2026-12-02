"""
Iterative retroactive matching across all photos in a run.

Round 1 is the classic retroactive pass: every runner without a bib is matched against the
gallery (face, body fallback, fused). Confident matches are then *promoted* -- their embeddings
are added to the gallery under the matched bib -- so later rounds can reach runners that only
resemble those newly matched views (e.g. back view -> side view -> bib visible).

Promotion is deliberately conservative:
- face/fused matches are promoted when their normalized score <= promote_face
- body-only matches need the stricter promote_body, and only their body embedding is added
- promoted embeddings carry no OCR confidence, so they can never relabel a bib
"""

from collections import Counter

import numpy as np

from .gallery import body_embedding, face_embedding


def _has_embedding(runner):
    return face_embedding(runner) is not None or body_embedding(runner) is not None


def run_match_rounds(runners, gallery, max_rounds=3, promote_face=0.75, promote_body=0.5, log=print):
    """
    Args:
        runners: runner records (association dicts) from all photos; updated in place
        gallery: RunnerGallery built from the OCR-associated runners
        max_rounds: maximum number of matching rounds (1 = single retroactive pass)
        promote_face: max normalized score for promoting a face/fused match
        promote_body: max normalized score for promoting a body-only match

    Returns:
        {'rounds': [{'round', 'matched': {source: n}, 'promoted': n}], 'by_source': {source: n}, 'total': n}
    """
    pending = [r for r in runners if not r.get('bib_number') and _has_embedding(r)]
    rounds, by_source = [], Counter()

    for rnd in range(1, max(1, max_rounds) + 1):
        if not pending or gallery.get_runner_count() == 0:
            break

        matches = gallery.identify_runner_fused([face_embedding(r) for r in pending],
                                                [body_embedding(r) for r in pending])
        still_pending, matched = [], Counter()
        promote_bibs, promote_faces, promote_bodies = [], [], []

        for runner, (bib, score, source) in zip(pending, matches):
            if not bib:
                still_pending.append(runner)
                continue
            runner.update(bib_number=bib, retroactive_match=True, match_source=source,
                          match_distance=score, match_round=rnd)
            matched[source] += 1

            face, body = face_embedding(runner), body_embedding(runner)
            if source in ('face', 'fused') and score <= promote_face:
                promote_bibs.append(bib)
                promote_faces.append(face)
                promote_bodies.append(body)
            elif source == 'body' and score <= promote_body and body is not None:
                promote_bibs.append(bib)
                promote_faces.append(None)
                promote_bodies.append(body)

        if promote_bibs:
            gallery.add_runner(promote_bibs, promote_faces, None, promote_bodies)

        rounds.append({'round': rnd, 'matched': dict(matched), 'promoted': len(promote_bibs)})
        by_source.update(matched)
        if log:
            detail = ', '.join(f"{k}: {v}" for k, v in sorted(matched.items())) or 'none'
            log(f"  Round {rnd}: {sum(matched.values())} matches ({detail}), {len(promote_bibs)} promoted")

        pending = still_pending
        # Without new gallery entries the next round would see exactly the same gallery.
        if not promote_bibs:
            break

    return {'rounds': rounds, 'by_source': dict(by_source), 'total': sum(by_source.values())}


def _unit(vectors):
    m = np.asarray(vectors, dtype=np.float32)
    return m / np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-12)


def _min_distance(query, embeddings):
    """Smallest cosine distance from one embedding to a set of them (inf if either is missing)."""
    if query is None or not embeddings:
        return float('inf')
    return float(1.0 - (_unit(embeddings) @ _unit([query])[0]).max())


def resolve_partial_reads(runners, face_threshold, body_threshold, leading_zero_misread=False):
    """
    Relabel runners whose OCR bib is a partial read of another runner's longer bib.

    A bib half hidden by an arm or a fold reads as a fragment ("338" for "3384"). Left alone, the
    same person enters the gallery under two numbers: later body matches between them look
    ambiguous and are rejected, or go to the fragment. A runner is relabelled only when their
    number is a contiguous part of a longer bib read elsewhere AND their face or body matches
    that bib's runners, so a real short bib on a different person keeps its number.

    With leading_zero_misread, a reading starting with 0 is assumed to have a misread first digit:
    the digits after the zeros are matched against bibs at least as long ("0857" -> "3857"), and if
    no such runner looks the same, the reading is dropped (bib_number None, 'misread' keeps it) so
    the runner is matched by face/body like any runner without a readable bib.

    Runners are updated in place: bib_number becomes the full bib and 'partial_read' keeps the
    fragment. Returns the number of runners relabelled.
    """
    def zero_led(bib):
        return leading_zero_misread and bib.startswith('0')

    by_bib = {}
    for r in runners:
        if r.get('bib_number'):
            by_bib.setdefault(r['bib_number'], []).append(r)
    faces = {b: [face_embedding(r) for r in rs if face_embedding(r) is not None] for b, rs in by_bib.items()}
    bodies = {b: [body_embedding(r) for r in rs if body_embedding(r) is not None] for b, rs in by_bib.items()}

    relabelled = 0
    for short in [b for b in by_bib if b.isdigit()]:
        if zero_led(short):
            core = short.lstrip('0')
            longer = [b for b in by_bib if not zero_led(b) and core and len(b) >= len(short) and core in b]
        else:
            longer = [b for b in by_bib if not zero_led(b) and len(b) > len(short) and short in b]
        for runner in by_bib[short]:
            best, best_score = None, float('inf')
            for bib in longer:
                # normalized like gallery.identify_runner_fused: distance / threshold, match < 1
                score = min(_min_distance(face_embedding(runner), faces[bib]) / face_threshold,
                            _min_distance(body_embedding(runner), bodies[bib]) / body_threshold)
                if score < best_score:
                    best, best_score = bib, score
            if best is not None and best_score < 1.0:
                runner.update(bib_number=best, partial_read=short)
                relabelled += 1
            elif zero_led(short):
                runner.update(bib_number=None, bib_bbox=None, misread=short)
                runner['confidence'] = {**runner.get('confidence', {}), 'is_confident': False}
    return relabelled
