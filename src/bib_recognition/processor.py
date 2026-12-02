"""
Main processing pipeline for race bib recognition.

Stages (all directories in a run share one gallery unless the caller resets it):
    1. detect    per image: OCR (+refine), faces, people + body ReID -> pixel-free record,
                 served from / stored to the per-folder detection cache
    2. associate per image: runner records from cached detections with current thresholds
    3. match     gallery from OCR-associated runners, then iterative retroactive rounds
    4. metadata  IPTC keywords per image; cache entries re-stamped after the write

Only one decoded image is alive at a time; results hold boxes, text and float32 embeddings.
"""

from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

from .association import associate_people_with_bibs
from .cache import DetectionCache, config_hash
from .device import apply_torch_budget, cuda_available, is_out_of_memory, plan_vram_budget
from .face_detection import FACE_MODEL_ID, FaceDetector
from .gallery import RunnerGallery, body_embedding, face_embedding
from .matching import resolve_partial_reads, run_match_rounds
from .memory import NullMonitor, release_gpu_memory, release_host_memory
from .identity import photo_key
from .metadata import cleanup_artifacts, update_bib_keywords, write_bib_numbers_to_metadata
from .ocr import DEFAULT_CANVAS_SIZE, OCR_MODEL_ID, BibOCR, quad_to_bbox
from .results import (exif_orientation, final_bibs, list_images, parse_bib_list, without_bibs,
                      without_zero_led_labels)

MIN_OCR_CANVAS = 1280


def parse_bib_range(bib_range):
    if not bib_range:
        return None
    start, end = (int(v) for v in bib_range.split("-"))
    return [start, end]


def touch_folder_caches(paths, use_cache=True):
    """Re-stamp folder-cache entries after we rewrote files (so the next run stays cached)."""
    by_folder = {}
    for p in paths:
        by_folder.setdefault(str(Path(p).parent), []).append(p)
    for folder, files in by_folder.items():
        cache_dir = Path(folder) / ".bibcache"
        if use_cache and cache_dir.is_dir():
            cache = DetectionCache.open(folder, config_digest="")  # touch() does not depend on the digest
            if cache is not None:
                try:
                    for f in files:
                        cache.touch(f)
                finally:
                    cache.close()
        cleanup_artifacts(folder)


def remove_event_folder(event, folder, write_metadata=True):
    """Forget a folder in an event; first remove the keywords the pipeline added to its reachable photos."""
    rows = event.remove_folder(folder)
    cleaned, not_cleaned, touched = 0, 0, []
    for row in rows:
        if not row['owned']:
            continue
        if not write_metadata or not Path(row['path']).exists():
            not_cleaned += 1
            continue
        if update_bib_keywords(row['path'], remove=row['owned']) is not None:
            cleaned += 1
            touched.append(row['path'])
        else:
            not_cleaned += 1
    event.commit()
    touch_folder_caches(touched)
    return {'photos': len(rows), 'keywords_removed_from': cleaned, 'not_cleaned': not_cleaned}


class BibRecognitionProcessor:
    """Main processor for race bib recognition"""

    def __init__(self, min_face_confidence=0.8, min_bib_confidence=0.5, bib_range=None, exclude_bibs=None,
                 use_reid=True, min_person_confidence=0.6,
                 face_match_threshold=0.4, body_match_threshold=0.3,
                 max_rounds=3, promote_face_score=0.75, promote_body_score=0.5,
                 ocr_canvas_size=DEFAULT_CANVAS_SIZE, max_vram_gb=None, half_precision=False,
                 use_cache=True, rebuild_cache=False, monitor=None, leading_zero_misread=False,
                 length_tiebreak=True):
        """
        Args:
            min_face_confidence: Minimum confidence for face detection (default: 0.8)
            min_bib_confidence: Minimum confidence for bib OCR (default: 0.5)
            bib_range: "start-end" range of bib numbers to consider
            exclude_bibs: numbers never treated as bibs, e.g. "2025,2026" (years printed on bibs);
                applied at matching time, so changing it needs no re-detection
            use_reid: Detect people and use body ReID as a matching fallback (default: True)
            min_person_confidence: Minimum confidence for person detection (default: 0.6)
            face_match_threshold / body_match_threshold: max gallery match distances
            max_rounds: retroactive matching rounds (1 = single pass)
            promote_face_score / promote_body_score: max normalized score to add a retroactive
                match's embeddings to the gallery for the next round
            ocr_canvas_size: EasyOCR detector canvas (main per-image VRAM lever)
            max_vram_gb: VRAM budget in GB; None = auto (free VRAM minus 10%); ignored without CUDA
            half_precision: fp16 autocast for the person detector and ReID on CUDA
            use_cache / rebuild_cache: per-folder detection cache behaviour
            leading_zero_misread: readings starting with 0 are misreads: re-read them, then resolve
                them against longer bibs or drop them (never tagged as read)
            length_tiebreak: break near-tied body matches in favour of a strictly longer bib
            monitor: memory.MemoryMonitor (optional)
        """
        self.monitor = monitor or NullMonitor()
        self.stats = Counter()

        self.vram_budget = plan_vram_budget(max_vram_gb) if cuda_available() else None
        if self.vram_budget is not None:
            apply_torch_budget(self.vram_budget)
            print(f"VRAM budget: {self.vram_budget.describe()}")

        self.face_detector = FaceDetector(vram_budget=self.vram_budget)
        self.use_reid = use_reid
        self.match_with_reid = use_reid  # can be switched off to re-match the same detections face-only
        self.min_person_confidence = min_person_confidence
        if use_reid:
            from .person_reid import PERSON_MODEL_ID, REID_MODEL_ID, PersonDetector, ReIDEmbedder
            self.person_detector = PersonDetector(half_precision=half_precision)
            self.reid_embedder = ReIDEmbedder(half_precision=half_precision)
            reid_models = [PERSON_MODEL_ID, REID_MODEL_ID]
        else:
            reid_models = []

        self.gallery = RunnerGallery(threshold=face_match_threshold, body_threshold=body_match_threshold,
                                     length_tiebreak=length_tiebreak)
        self.min_face_confidence = min_face_confidence
        self.min_bib_confidence = min_bib_confidence
        self.bib_range = parse_bib_range(bib_range)
        self.exclude_bibs = (parse_bib_list(exclude_bibs) if exclude_bibs is None or isinstance(exclude_bibs, str)
                             else {str(b) for b in exclude_bibs})
        if self.exclude_bibs:
            print(f"Ignoring numbers: {', '.join(sorted(self.exclude_bibs))}")
        self.leading_zero_misread = leading_zero_misread
        self.ocr = BibOCR(bib_range=self.bib_range, min_bib_confidence=min_bib_confidence,
                          canvas_size=ocr_canvas_size, leading_zero_misread=leading_zero_misread)

        self.max_rounds = max_rounds
        self.promote_face_score = promote_face_score
        self.promote_body_score = promote_body_score

        self.use_cache = use_cache
        self.rebuild_cache = rebuild_cache
        # Everything that changes detection output; matching thresholds are deliberately excluded.
        self.cache_digest = config_hash(
            models=[OCR_MODEL_ID, FACE_MODEL_ID, *reid_models],
            bib_range=self.bib_range, min_bib_confidence=min_bib_confidence,
            ocr_canvas_size=ocr_canvas_size, half_precision=half_precision and cuda_available(),
            refine=2,  # 2: refinement never shortens a reading or adds a leading zero
            # only when on, so existing caches stay valid for the default
            **({'leading_zero_misread': True} if leading_zero_misread else {}),
        )

    # ------------------------------------------------------------------ stage 1: detection

    def _detect_once(self, image_path, refine_bibs, canvas_size):
        img = Image.open(image_path)
        orientation = exif_orientation(img)
        img.load()
        if img.mode != "RGB":
            img = img.convert("RGB")
        width, height = img.size
        pixels = np.asarray(img)
        img = Image.fromarray(pixels)  # shares the array's buffer: one full-resolution copy in memory

        with self.monitor.stage("ocr"):
            ocr_result = self.ocr.detect_text_regions(pixels, canvas_size=canvas_size)
        release_gpu_memory()  # drop cached blocks from the largest activation before other models run

        bib_boxes = []
        for quad, label, conf in zip(ocr_result['quad_boxes'], ocr_result['labels'], ocr_result['confidences']):
            if label.isdigit():
                bbox = [int(v) for v in quad_to_bbox(quad)]
                bib_boxes.append({'number': label, 'original_number': label, 'bbox': bbox,
                                  'size': max(bbox[2], bbox[3]), 'confidence': float(conf)})

        if refine_bibs and bib_boxes:
            with self.monitor.stage("refine"):
                for bib in bib_boxes:
                    refined = self.ocr.refine_bib_number(img, bib['bbox'], bib['original_number'], bib['confidence'])
                    if refined and refined != bib['original_number']:
                        bib['number'] = refined

        with self.monitor.stage("faces"):
            faces = self.face_detector.detect_faces(pixels)

        people = []
        if self.use_reid:
            with self.monitor.stage("people"):
                people = self.person_detector.detect(img)
            with self.monitor.stage("reid"):
                for person, emb in zip(people, self.reid_embedder.embed(img, [p['bbox'] for p in people])):
                    person['embedding'] = emb

        del img, pixels
        return {
            'image_path': str(image_path),
            'width': width,
            'height': height,
            'exif_orientation': orientation,
            'faces': faces,
            'people': people,
            'bib_boxes': bib_boxes,
            'ocr_labels': [str(label) for label in ocr_result['labels']],
        }

    def detect(self, image_path, refine_bibs=True):
        """
        Detect everything in one image and return a pixel-free record.

        On a GPU out-of-memory error the cache is emptied and the image retried with half the OCR
        canvas (down to 1280) and half the ReID batch; if that still fails the error propagates.
        """
        canvas = self.ocr.canvas_size
        while True:
            try:
                return self._detect_once(image_path, refine_bibs, canvas)
            except Exception as e:
                if not is_out_of_memory(e) or canvas <= MIN_OCR_CANVAS:
                    raise
                release_gpu_memory()
                release_host_memory()
                canvas = max(MIN_OCR_CANVAS, canvas // 2)
                if self.use_reid:
                    self.reid_embedder.batch_size = max(1, self.reid_embedder.batch_size // 2)
                self.stats['oom_fallbacks'] += 1
                self.monitor.count('oom_fallbacks')
                print(f"  ! Out of GPU memory on {Path(image_path).name}; retrying with OCR canvas {canvas}")

    def detect_directories(self, image_dirs):
        """
        Stage 1 for every image in every directory, using the detection cache.

        Returns:
            (records, errors, image_count)
        """
        groups = [(str(d), list_images(str(d))) for d in image_dirs]
        total = sum(len(files) for _, files in groups)
        records, errors = [], []
        idx = 0

        for folder, files in groups:
            if len(groups) > 1:
                print(f"\nFolder: {folder} ({len(files)} images)")
            cache = DetectionCache.open(folder, self.cache_digest) if self.use_cache and files else None
            try:
                for path in files:
                    idx += 1
                    name = Path(path).name
                    try:
                        record = None if (cache is None or self.rebuild_cache) else cache.get(path)
                        if record is not None:
                            self.stats['cached'] += 1
                            status = "cached"
                        else:
                            with self.monitor.stage("detect_total"):
                                record = self.detect(path)
                            self.stats['detected'] += 1
                            status = "detected"
                            if cache is not None:
                                cache.put(path, record)
                            release_host_memory()
                        records.append(record)
                        print(f"[{idx}/{total}] {name}: {status} - {len(record['faces'])} faces, "
                              f"{len(record['people'])} people, {len(record['bib_boxes'])} bibs")
                    except Exception as e:
                        if is_out_of_memory(e):
                            self.stats['oom_failures'] += 1
                        msg = f"Error processing {name}: {e}"
                        print(f"[{idx}/{total}] ✗ {msg}")
                        errors.append(msg)
            finally:
                if cache is not None:
                    cache.close()
        return records, errors, total

    # ------------------------------------------------------------------ stage 2: association

    def associate(self, record, verbose=False):
        """Runner records for one detection record with the current thresholds."""
        return associate_people_with_bibs(
            record['faces'],
            record['people'] if self.match_with_reid else [],
            record['bib_boxes'],
            record['width'],
            record['height'],
            min_face_confidence=self.min_face_confidence,
            min_bib_confidence=self.min_bib_confidence,
            min_person_confidence=self.min_person_confidence,
            verbose=verbose,
        )

    # ------------------------------------------------------------------ stage 3: matching

    def match(self, records):
        """
        Associate every record, build the gallery and run the retroactive rounds.

        Returns:
            (results, match_stats); each result is a shallow copy of its record plus 'associations'
        """
        with self.monitor.stage("matching"):
            records = [without_bibs(rec, self.exclude_bibs) for rec in records]
            if self.leading_zero_misread:
                records = [without_zero_led_labels(rec) for rec in records]
            results = [{**rec, 'associations': self.associate(rec)} for rec in records]
            runners = [a for r in results for a in r['associations']]
            partial = resolve_partial_reads(runners, self.gallery.threshold, self.gallery.body_threshold,
                                            leading_zero_misread=self.leading_zero_misread)
            misread = sum(1 for a in runners if a.get('misread'))

            print(f"\n{'=' * 60}\nGALLERY + MATCHING\n{'=' * 60}")
            print(f"Adding {len(runners)} runner records from {len(results)} images to the gallery...")
            if partial:
                print(f"Relabelled {partial} partial bib read(s) (e.g. 338 → 3384) to the matching full bib")
            if misread:
                print(f"Dropped {misread} unresolved zero-led reading(s); those runners are matched by face/body")
            self.gallery.add_associations(runners)
            print(f"Known runners: {self.gallery.get_runner_count()}  "
                  f"unknown: {self.gallery.get_unknown_runner_count()}")

            stats = run_match_rounds(runners, self.gallery, max_rounds=self.max_rounds,
                                     promote_face=self.promote_face_score,
                                     promote_body=self.promote_body_score)
            print(f"  ✓ {stats['total']} retroactive matches in {len(stats['rounds'])} round(s)")
        return results, stats

    # ------------------------------------------------------------------ stage 4: metadata

    def write_metadata(self, results, include_all_detected_bibs=True, overwrite_metadata=False):
        print(f"\n{'=' * 60}\nWRITING METADATA\n{'=' * 60}")
        written = 0
        by_folder = {}
        for result in results:
            by_folder.setdefault(str(Path(result['image_path']).parent), []).append(result)

        with self.monitor.stage("metadata"):
            for folder, folder_results in by_folder.items():
                cache = DetectionCache.open(folder, self.cache_digest) if self.use_cache else None
                try:
                    for result in folder_results:
                        bibs = list(final_bibs(result, include_all_detected_bibs))
                        if not bibs:
                            continue
                        if write_bib_numbers_to_metadata(result['image_path'], bibs, metadata_field='keywords',
                                                         backup=True, overwrite=overwrite_metadata):
                            written += 1
                            print(f"  ✓ {Path(result['image_path']).name}: {', '.join(sorted(bibs))}")
                            if cache is not None:
                                cache.touch(result['image_path'])
                finally:
                    if cache is not None:
                        cache.close()
                deleted = cleanup_artifacts(folder)
                if deleted:
                    print(f"  ✓ Deleted {deleted} artifact file(s) in {folder}")
        return written

    # ------------------------------------------------------------------ orchestration

    def reset_gallery(self):
        """Start a fresh gallery with the same thresholds (e.g. between separate runs)."""
        self.gallery = RunnerGallery(threshold=self.gallery.threshold,
                                     body_threshold=self.gallery.body_threshold,
                                     body_ratio=self.gallery.body_ratio,
                                     length_tiebreak=self.gallery.length_tiebreak)

    def process_directories(self, image_dirs, write_metadata=True, include_all_detected_bibs=True,
                            overwrite_metadata=False, return_results=False):
        """
        Run all stages over one or more directories with a single shared gallery.

        Returns:
            Dictionary with success status and statistics (and 'results' if return_results)
        """
        image_dirs = [str(d) for d in image_dirs]
        self.stats = Counter()
        records, errors, total = self.detect_directories(image_dirs)

        if not records and not errors:
            return {'success': False, 'message': f"No image files found in {', '.join(image_dirs)}",
                    'images_processed': 0}

        results, match_stats = self.match(records)
        metadata_written = self.write_metadata(results, include_all_detected_bibs, overwrite_metadata) \
            if write_metadata else 0

        print(f"\n{'=' * 60}\nSUMMARY\n{'=' * 60}")
        print(f"Images processed: {len(records)}/{total}  "
              f"(cached {self.stats['cached']}, detected {self.stats['detected']})")
        print(f"Metadata written: {metadata_written}")
        print(f"Known runners: {self.gallery.get_runner_count()}")
        print(f"Unknown runners: {self.gallery.get_unknown_runner_count()}")
        if match_stats['by_source']:
            print(f"Retroactive matches by source: {match_stats['by_source']}")
        if self.stats['oom_fallbacks'] or self.stats['oom_failures']:
            print(f"GPU out-of-memory: {self.stats['oom_fallbacks']} retried, "
                  f"{self.stats['oom_failures']} failed")
        if errors:
            print(f"Errors: {len(errors)}")

        summary = {
            'success': len(errors) == 0,
            'images_processed': len(records),
            'images_total': total,
            'metadata_written': metadata_written,
            'runners_identified': self.gallery.get_runner_count(),
            'retroactive_matches': match_stats['by_source'],
            'match_rounds': match_stats['rounds'],
            'cache': {'cached': self.stats['cached'], 'detected': self.stats['detected']},
            'oom': {'fallbacks': self.stats['oom_fallbacks'], 'failures': self.stats['oom_failures']},
            'vram_budget': self.vram_budget.describe() if self.vram_budget else None,
            'errors': errors,
        }
        if return_results:
            summary['results'] = results
        return summary

    # ------------------------------------------------------------------ events

    def sync_event_tags(self, event, run_id, write_metadata=True):
        """
        Write each photo's desired tags where they differ from what was last synced.

        Only keywords the pipeline added itself (owned_tags) are ever removed. Photos that cannot
        be reached stay pending until a later run finds them.

        Returns:
            dict with 'new', 'earlier' (lists of (name, added, removed)), 'pending' and 'dry_run'
        """
        out = {'new': [], 'earlier': [], 'pending': [], 'dry_run': []}
        written_paths = []
        for row in event.pending():
            desired, synced, owned = set(row['desired']), set(row['synced']), set(row['owned'])
            to_add = sorted(desired - synced)
            to_remove = sorted(owned - desired)
            name = row['filename']
            bucket = 'new' if row['added_run'] == run_id else 'earlier'

            if not Path(row['path']).exists():
                if to_add or to_remove:
                    out['pending'].append((row['path'], to_add, to_remove))
                continue
            if not write_metadata:
                if to_add or to_remove:
                    out['dry_run'].append((name, to_add, to_remove, bucket))
                continue

            result = update_bib_keywords(row['path'], add=to_add, remove=to_remove)
            if result is None:
                out['pending'].append((row['path'], to_add, to_remove))
                continue
            added, removed = result
            event.mark_synced(row['key'], desired, (owned - set(to_remove)) | set(added))
            # Commit per photo: if the run dies mid-sync, keywords already written stay recorded as
            # ours (owned_tags). Otherwise a re-run would see them as pre-existing and never remove them.
            event.commit()
            if to_add or to_remove:
                out[bucket].append((name, to_add, to_remove))
            if added or removed:
                written_paths.append(row['path'])

        event.commit()
        touch_folder_caches(written_paths, self.use_cache)
        return out

    def process_event(self, event, new_dirs, write_metadata=True, include_all_detected_bibs=True):
        """
        Add new folders to an event, re-match every photo in the event, and reconcile tags.

        Earlier photos are not re-detected: their stored records take part in matching even when
        their folders are offline, so new photos can be tagged from them and vice versa.
        """
        new_dirs = [str(Path(d).resolve()) for d in new_dirs]
        self.stats = Counter()
        run_id = event.start_run(new_dirs, {
            'min_face_confidence': self.min_face_confidence, 'min_bib_confidence': self.min_bib_confidence,
            'bib_range': self.bib_range, 'exclude_bibs': sorted(self.exclude_bibs),
            'leading_zero_misread': self.leading_zero_misread,
            'length_tiebreak': self.gallery.length_tiebreak, 'use_reid': self.use_reid, 'max_rounds': self.max_rounds,
            'face_match_threshold': self.gallery.threshold, 'body_match_threshold': self.gallery.body_threshold,
            'include_all_detected_bibs': include_all_detected_bibs, 'detection_config': self.cache_digest,
        })
        stats = Counter()

        # 1. Detect new folders (folder cache applies) and store their records in the event
        errors = []
        if new_dirs:
            records, errors, _ = self.detect_directories(new_dirs)
            for folder in new_dirs:
                event.register_folder(folder)
            for record in records:
                path = Path(record['image_path']).resolve()
                key = event.resolve_key(photo_key(path), path)
                stats[event.upsert(key, record, run_id)] += 1
            event.prune_folders()
            event.commit()
            print(f"\nEvent: {stats['new']} new photo(s), {stats['relocated']} relocated, "
                  f"{stats['updated']} refreshed")

        # 2-3. Match the whole event: one gallery from every photo, then the matching rounds
        entries = event.records()
        offline = sum(1 for _, rec in entries if not Path(rec['image_path']).exists())
        print(f"Matching all {len(entries)} photo(s) in the event"
              + (f" ({offline} currently offline; their stored detections still count)" if offline else ""))
        self.reset_gallery()
        results, match_stats = self.match([rec for _, rec in entries]) if entries else ([], {'rounds': [], 'by_source': {}, 'total': 0})

        # 4. Desired tags per photo, then write the differences
        for (key, _), result in zip(entries, results):
            event.set_desired(key, final_bibs(result, include_all_detected_bibs))
        event.commit()
        changes = self.sync_event_tags(event, run_id, write_metadata)

        # 5. Report
        print(f"\n{'=' * 60}\nEVENT TAG UPDATES\n{'=' * 60}")

        def fmt(add, rem):
            return " ".join([*(f"+{b}" for b in add), *(f"-{b}" for b in rem)]) or "(no change)"

        for name, add, rem in changes['new']:
            print(f"  ✓ new      {name}: {fmt(add, rem)}")
        for name, add, rem in changes['earlier']:
            print(f"  ✎ earlier  {name}: {fmt(add, rem)}")
        for name, add, rem, bucket in changes['dry_run']:
            print(f"  · would update ({bucket}) {name}: {fmt(add, rem)}")
        for path, add, rem in changes['pending']:
            print(f"  ⏸ pending  {path}: {fmt(add, rem)} (not reachable; applied when the folder is available)")

        stats.update({
            'photos_in_event': len(entries),
            'offline_photos': offline,
            'new_tagged': len(changes['new']),
            'earlier_changed': len(changes['earlier']),
            'pending': len(changes['pending']),
            'dry_run': len(changes['dry_run']),
            'retroactive_matches': match_stats['total'],
            'detected': self.stats['detected'],
            'cached': self.stats['cached'],
            'errors': len(errors),
        })
        event.finish_run(run_id, dict(stats))
        print(f"\nEvent summary: {len(entries)} photos · new tagged {stats['new_tagged']} · "
              f"earlier updated {stats['earlier_changed']} · pending {stats['pending']}"
              + (f" · dry-run changes {stats['dry_run']}" if not write_metadata else ""))
        return {'success': not errors, 'errors': errors, 'stats': dict(stats), 'changes': changes,
                'match_rounds': match_stats['rounds']}

    def process_directory(self, image_dir, write_metadata=True, include_all_detected_bibs=True,
                          overwrite_metadata=False, return_results=False):
        """Single-directory wrapper around process_directories."""
        return self.process_directories([image_dir], write_metadata, include_all_detected_bibs,
                                        overwrite_metadata, return_results)

    def process_image(self, image_path, refine_bibs=True, skip_gallery_ops=False):
        """
        Detect + associate one image (and optionally identify against the current gallery).

        Returns:
            record plus 'associations' and 'identifications'
        """
        record = self.detect(image_path, refine_bibs)
        result = {**record, 'associations': self.associate(record, verbose=True), 'identifications': []}
        if not skip_gallery_ops and result['associations']:
            matches = self.gallery.identify_runner_fused([face_embedding(a) for a in result['associations']],
                                                         [body_embedding(a) for a in result['associations']])
            for assoc, (bib, score, source) in zip(result['associations'], matches):
                result['identifications'].append({
                    'face_bbox': assoc['face']['bbox'] if assoc['face'] else None,
                    'person_bbox': assoc['person']['bbox'] if assoc['person'] else None,
                    'bib_from_ocr': assoc['bib_number'],
                    'bib_from_gallery': bib,
                    'match_distance': score,
                    'match_source': source,
                })
        return result
