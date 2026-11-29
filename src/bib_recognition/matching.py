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
