"""
Runner gallery for tracking faces, bodies and bib numbers across multiple photos.

Two embedding modalities are indexed per bib:
- face: InsightFace ArcFace embeddings (highly discriminative)
- body: OSNet person ReID embeddings (clothing/appearance; valid within one race)

Identification fuses both: face when it matches, body as a fallback when the face is
missing or its best match is too weak, and a boosted score when both agree.
"""

import numpy as np
from scipy.spatial.distance import cosine, euclidean
from sklearn.neighbors import NearestNeighbors

NO_MATCH = (None, float('inf'))


def compare_faces(embedding1, embedding2, metric='cosine'):
    """Distance between two embeddings (lower = more similar)."""
    if embedding1 is None or embedding2 is None:
        return float('inf')
    if metric == 'cosine':
        return cosine(embedding1, embedding2)
    return euclidean(embedding1, embedding2)


def face_embedding(record):
    face = record.get('face')
    return face.get('embedding') if face else None


def body_embedding(record):
    person = record.get('person')
    return person.get('embedding') if person else None


def _is_batch(embeddings):
    """True for a list of embeddings (or Nones), False for a single embedding vector."""
    return (isinstance(embeddings, list) and len(embeddings) > 0
            and (embeddings[0] is None or isinstance(embeddings[0], (list, np.ndarray))))


class EmbeddingIndex:
    """Nearest-neighbour index over labelled embeddings."""

    def __init__(self, metric='cosine'):
        self.metric = metric
        self.labels = []
        self.knn = None

    def build(self, labelled):
        """labelled: iterable of (label, embedding)"""
        pairs = list(labelled)
        self.labels = [label for label, _ in pairs]
        if pairs:
            self.knn = NearestNeighbors(metric=self.metric).fit(np.asarray([e for _, e in pairs]))
        else:
            self.knn = None

    def __len__(self):
        return len(self.labels)

    def nearest(self, embeddings, k=1):
        """For each query, a best-first list of up to k (label, distance) pairs."""
        if self.knn is None or not embeddings:
            return [[] for _ in embeddings]
        k = min(k, len(self.labels))
        distances, indices = self.knn.kneighbors(np.asarray(embeddings), n_neighbors=k)
        return [[(self.labels[j], float(d)) for d, j in zip(drow, irow)]
                for drow, irow in zip(distances, indices)]


class RunnerGallery:
    """
    Gallery of runners keyed by bib number. Every OCR-read bib keeps its own entry: a face that
    looks like another bib's runner is appended under its own bib and never relabels or removes
    the other one (look-alikes may both match later photos; nearest view wins).
    """

    def __init__(self, threshold=0.4, metric='cosine', body_threshold=0.3, body_ratio=0.9,
                 length_tiebreak=True):
        """
        Args:
            threshold: face distance threshold for a match (default: 0.4)
            metric: distance metric ('cosine' or 'euclidean')
            body_threshold: body ReID distance threshold for a match (default: 0.3)
            body_ratio: body match is rejected as ambiguous unless
                        best_distance < body_ratio * second_best_bib_distance (default: 0.9)
            length_tiebreak: in such a near-tie, pick the bib that is strictly longer than every
                        other near-tied bib (a short read is often part of a longer bib); bibs of
                        equal length (e.g. teammates in identical shirts) are still rejected
        """
        self.threshold = threshold
        self.body_threshold = body_threshold
        self.body_ratio = body_ratio
        self.length_tiebreak = length_tiebreak
        self.metric = metric

        self.gallery = {}       # bib -> list of face embeddings
        self.body_gallery = {}  # bib -> list of body embeddings
        self.bib_confidence = {}  # bib -> {'confidence', 'size', 'info'}

        # Unknown runners: {'id', 'modality': 'face'|'body', 'embeddings', 'representative_embedding'}
        self.unknown_runners = []
        self.next_unknown_id = 1

        self.face_index = EmbeddingIndex(metric)
        self.body_index = EmbeddingIndex(metric)
        self.unknown_face_index = EmbeddingIndex(metric)
        self.unknown_body_index = EmbeddingIndex(metric)

    # ------------------------------------------------------------------ indices

    def _rebuild_gallery_index(self):
        self.face_index.build((bib, e) for bib, embs in self.gallery.items() for e in embs)
        self.body_index.build((bib, e) for bib, embs in self.body_gallery.items() for e in embs)

    def _rebuild_unknown_index(self):
        for modality, index in (('face', self.unknown_face_index), ('body', self.unknown_body_index)):
            index.build((r['id'], r['representative_embedding'])
                        for r in self.unknown_runners if r['modality'] == modality)

    # ------------------------------------------------------------------ matching

    def _match_faces(self, embeddings):
        results = [NO_MATCH] * len(embeddings)
        valid = [i for i, e in enumerate(embeddings) if e is not None]
        for i, nn in zip(valid, self.face_index.nearest([embeddings[i] for i in valid])):
            if nn and nn[0][1] < self.threshold:
                results[i] = nn[0]
        return results

    def _match_bodies(self, embeddings, k=20):
        """Body matching with a distinct-bib ratio test to reject ambiguous look-alikes."""
        results = [NO_MATCH] * len(embeddings)
        valid = [i for i, e in enumerate(embeddings) if e is not None]
        for i, nn in zip(valid, self.body_index.nearest([embeddings[i] for i in valid], k=k)):
            best_per_bib = {}
            for label, dist in nn:  # nn is sorted ascending, so first hit per label is its min
                best_per_bib.setdefault(label, dist)
            ranked = list(best_per_bib.items())
            if not ranked or ranked[0][1] >= self.body_threshold:
                continue
            if len(ranked) > 1 and ranked[0][1] >= self.body_ratio * ranked[1][1]:
                winner = self._break_length_tie(ranked) if self.length_tiebreak else None
                if winner is not None:
                    results[i] = winner
                continue
            results[i] = ranked[0]
        return results

    def _break_length_tie(self, ranked):
        """
        ranked: (bib, distance) ascending, one per bib, with a failed ratio test. The near-tied
        bibs are those within the ratio of the best and under the threshold; the unique longest of
        them wins, else None.
        """
        best = ranked[0][1]
        tied = [(bib, d) for bib, d in ranked if d < self.body_threshold and best >= self.body_ratio * d]
        longest = max(len(bib) for bib, _ in tied)
        winners = [t for t in tied if len(t[0]) == longest]
        return winners[0] if len(winners) == 1 else None

    def identify_runner(self, face_embedding):
        """
        Face-only identification against known runners.

        Returns:
            single embedding: (bib_number, distance) or (None, inf)
            list of embeddings: list of those tuples
        """
        if _is_batch(face_embedding):
            return self._match_faces(face_embedding)
        if face_embedding is None:
            return NO_MATCH
        return self._match_faces([face_embedding])[0]

    def identify_runner_fused(self, face_embeddings, body_embeddings):
        """
        Identify runners using face and body embeddings together (batch).

        Decision per runner:
          - face and body agree           -> source 'fused', score = face_norm * body_norm
          - only one matches               -> that modality
          - both match different bibs      -> the lower normalized distance wins
        Normalized distance = distance / modality threshold, so scores are in [0, 1).

        Returns:
            list of (bib_number | None, score, source | None)
        """
        n = len(face_embeddings)
        if len(body_embeddings) != n:
            raise ValueError("face_embeddings and body_embeddings must have the same length")

        faces = self._match_faces(face_embeddings)
        bodies = self._match_bodies(body_embeddings)

        results = []
        for (face_bib, face_d), (body_bib, body_d) in zip(faces, bodies):
            nf = face_d / self.threshold if face_bib else None
            nb = body_d / self.body_threshold if body_bib else None
            if face_bib and body_bib:
                if face_bib == body_bib:
                    results.append((face_bib, nf * nb, 'fused'))
                elif nf <= nb:
                    results.append((face_bib, nf, 'face'))
                else:
                    results.append((body_bib, nb, 'body'))
            elif face_bib:
                results.append((face_bib, nf, 'face'))
            elif body_bib:
                results.append((body_bib, nb, 'body'))
            else:
                results.append((None, float('inf'), None))
        return results

    # ------------------------------------------------------------------ adding

    def add_runner(self, bib_number, face_embedding, confidence_info=None, body_embedding=None):
        """
        Add runner(s) to the gallery under their own bib (append only: an existing bib is never
        relabelled or removed, whatever face or body it resembles). The best OCR confidence per
        bib is kept for reporting.

        Batch mode: pass lists for bib_number, face_embedding and (optionally)
        confidence_info / body_embedding; entries may be None.
        """
        if isinstance(bib_number, list):
            n = len(bib_number)
            faces = face_embedding if face_embedding is not None else [None] * n
            confs = confidence_info if isinstance(confidence_info, list) else [confidence_info] * n
            bodies = body_embedding if body_embedding is not None else [None] * n
            if not (len(faces) == len(confs) == len(bodies) == n):
                raise ValueError("bib_numbers and embeddings must have the same length")
            return self._add_runner_batch(bib_number, faces, confs, bodies)

        if face_embedding is None and body_embedding is None:
            return
        return self._add_runner_batch([bib_number], [face_embedding], [confidence_info], [body_embedding])

    def _add_runner_batch(self, bib_numbers, face_embeddings, confidence_infos, body_embeddings):
        for bib, face, conf, body in zip(bib_numbers, face_embeddings, confidence_infos, body_embeddings):
            if face is None and body is None:
                continue

            new_conf = conf.get('bib_ocr', 0.0) if conf else 0.0
            if face is not None:
                self.gallery.setdefault(bib, []).append(face)
            if body is not None:
                self.body_gallery.setdefault(bib, []).append(body)

            if conf and new_conf > self.bib_confidence.get(bib, {}).get('confidence', 0.0):
                self.bib_confidence[bib] = {
                    'confidence': new_conf,
                    'size': conf.get('bib_size', 0),
                    'info': conf.get('bib_info'),
                }

        self._rebuild_gallery_index()

    def add_unknown_runner(self, face_embedding, body_embedding=None):
        """
        Add runner(s) without a bib. Matches against known runners first (fused), then
        clusters the rest into UNKNOWN_<id> groups by face, or by body when no face exists.

        Returns:
            bib number / "UNKNOWN_X" (single) or a list of them (batch)
        """
        if _is_batch(face_embedding) or _is_batch(body_embedding):
            n = len(face_embedding) if face_embedding is not None else len(body_embedding)
            return self._add_unknown_runner_batch(face_embedding or [None] * n, body_embedding or [None] * n)
        if face_embedding is None and body_embedding is None:
            return None
        return self._add_unknown_runner_batch([face_embedding], [body_embedding])[0]

    def _add_unknown_runner_batch(self, face_embeddings, body_embeddings):
        matches = self.identify_runner_fused(face_embeddings, body_embeddings)

        results = [None] * len(face_embeddings)
        pending = []  # (position, modality, embedding)
        expand_bibs, expand_faces = [], []

        for i, (face, body, (bib, _, source)) in enumerate(zip(face_embeddings, body_embeddings, matches)):
            if bib:
                results[i] = bib
                # Grow the known gallery with face matches only (body matches could drift).
                if face is not None and source in ('face', 'fused'):
                    expand_bibs.append(bib)
                    expand_faces.append(face)
            elif face is not None:
                pending.append((i, 'face', face))
            elif body is not None:
                pending.append((i, 'body', body))

        by_id = {r['id']: r for r in self.unknown_runners}
        for modality, index, threshold in (('face', self.unknown_face_index, self.threshold),
                                           ('body', self.unknown_body_index, self.body_threshold)):
            items = [(pos, emb) for pos, m, emb in pending if m == modality]
            if not items:
                continue
            for (pos, emb), nn in zip(items, index.nearest([emb for _, emb in items])):
                if nn and nn[0][1] < threshold:
                    runner = by_id[nn[0][0]]
                    runner['embeddings'].append(emb)
                else:
                    runner = {'id': self.next_unknown_id, 'modality': modality,
                              'embeddings': [emb], 'representative_embedding': emb}
                    self.next_unknown_id += 1
                    self.unknown_runners.append(runner)
                    by_id[runner['id']] = runner
                results[pos] = f"UNKNOWN_{runner['id']}"

        if pending:
            self._rebuild_unknown_index()
        if expand_bibs:
            self.add_runner(expand_bibs, expand_faces)
        return results

    def add_associations(self, associations):
        """Add runner records (from association.associate_people_with_bibs) in one batch."""
        if not associations:
            return

        known = ([], [], [], [])  # bibs, faces, confidences, bodies
        unknown = ([], [])        # faces, bodies

        for rec in associations:
            fe, be = face_embedding(rec), body_embedding(rec)
            if fe is None and be is None:
                continue
            if rec['bib_number']:
                for lst, val in zip(known, (rec['bib_number'], fe, rec.get('confidence'), be)):
                    lst.append(val)
            else:
                unknown[0].append(fe)
                unknown[1].append(be)

        if known[0]:
            self.add_runner(known[0], known[1], known[2], known[3])
        if unknown[0]:
            self._add_unknown_runner_batch(unknown[0], unknown[1])

    # ------------------------------------------------------------------ stats

    def get_runner_count(self):
        """Number of unique runners with known bib numbers."""
        return len(set(self.gallery) | set(self.body_gallery))

    def get_unknown_runner_count(self):
        """Number of unknown runners (without bib numbers)."""
        return len(self.unknown_runners)
