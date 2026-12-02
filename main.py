#!/usr/bin/env python3
"""
Race Bib Recognition - Main Entry Point

Process race photos to detect and tag bib numbers using OCR and face recognition.
"""

import sys
import argparse
from pathlib import Path
from datetime import datetime

# Add src directory to path
sys.path.insert(0, str(Path(__file__).parent / 'src'))

from bib_recognition.processor import BibRecognitionProcessor


def build_parser():
    parser = argparse.ArgumentParser(
        description='Process race photos to detect and tag bib numbers',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s /path/to/photos
  %(prog)s race/part_0 race/part_1             # one shared gallery across folders
  %(prog)s race_a race_b --separate-galleries  # different races: match separately
  %(prog)s /path/to/photos --no-metadata --memory-report
  %(prog)s /path/to/photos --no-reid

Events (photos that arrive in batches, e.g. from several photographers):
  %(prog)s --event race.bibevent photographer_a      # first batch
  %(prog)s --event race.bibevent photographer_b      # later batch: matched against A, A re-tagged too
  %(prog)s --event race.bibevent                     # re-match + apply pending updates
  %(prog)s --event race.bibevent --event-status
        """
    )

    parser.add_argument('directories', nargs='*', type=str,
                        help='One or more directories of race photos. Folders processed together share '
                             'one runner gallery (treated as the same race) unless --separate-galleries. '
                             'Optional with --event.')

    g = parser.add_argument_group('events (batches of the same race over time)')
    g.add_argument('--event', type=str,
                   help='Event file (created if missing). New folders are added to the event and every '
                        'photo in it is re-matched; earlier photos are re-tagged when new photos change '
                        'their tags. Only keywords this tool added are ever removed.')
    g.add_argument('--event-status', action='store_true',
                   help='Show the event\'s folders (online/offline), photo counts and pending updates, then exit')
    g.add_argument('--event-remove-folder', type=str, metavar='DIR',
                   help='Remove a folder from the event (removing the keywords this tool added to its '
                        'reachable photos), then exit')

    g = parser.add_argument_group('detection')
    g.add_argument('--min-face-confidence', type=float, default=0.8,
                   help='Minimum confidence for face detection (default: 0.8)')
    g.add_argument('--min-bib-confidence', type=float, default=0.5,
                   help='Minimum confidence for bib OCR (default: 0.5)')
    g.add_argument('--bib-range', type=str,
                   help='Only add bib numbers within the associated range to metadata. (ex. 3000-4000)')
    g.add_argument('--exclude-bibs', type=str, metavar='N[,N...]',
                   help='Comma-separated numbers never treated as bibs, e.g. years printed on bibs or '
                        'banners (ex. 2025,2026). Changing it needs no re-detection.')
    g.add_argument('--leading-zero-misread', action='store_true',
                   help='Treat readings that start with 0 as misreads (for races without zero-padded bibs): '
                        're-read them, then relabel to a matching longer bib (0857 -> 3857) or drop them')
    g.add_argument('--no-reid', action='store_true',
                   help='Disable person detection / body ReID fallback (face-only matching)')
    g.add_argument('--min-person-confidence', type=float, default=0.6,
                   help='Minimum confidence for person (body) detection (default: 0.6)')

    g = parser.add_argument_group('matching')
    g.add_argument('--face-match-threshold', type=float, default=0.4,
                   help='Max face embedding cosine distance for a gallery match (default: 0.4)')
    g.add_argument('--body-match-threshold', type=float, default=0.3,
                   help='Max body ReID cosine distance for a gallery match (default: 0.3)')
    g.add_argument('--max-rounds', type=int, default=3,
                   help='Retroactive matching rounds; matches from one round seed the next (default: 3)')
    g.add_argument('--promote-face-score', type=float, default=0.75,
                   help='Max normalized score for a face/fused match to seed later rounds (default: 0.75)')
    g.add_argument('--promote-body-score', type=float, default=0.5,
                   help='Max normalized score for a body-only match to seed later rounds (default: 0.5)')
    g.add_argument('--no-length-tiebreak', action='store_true',
                   help='Reject every near-tied body match instead of preferring a strictly longer bib '
                        '(e.g. 3827 over 7 when the runner looks equally like both)')
    g.add_argument('--separate-galleries', action='store_true',
                   help='Match each directory on its own (use when folders are different races)')

    g = parser.add_argument_group('metadata')
    g.add_argument('--no-metadata', action='store_true', help='Skip writing bib numbers to image metadata')
    g.add_argument('--only-associated-bibs', action='store_true',
                   help='Only write bib numbers associated with a runner (exclude unassociated OCR text)')
    g.add_argument('--overwrite-metadata', action='store_true',
                   help='Overwrite existing metadata instead of appending to it')

    g = parser.add_argument_group('memory and cache')
    g.add_argument('--max-vram-gb', type=float,
                   help='GPU memory budget in GB (default: auto = free VRAM at start-up minus 10%%)')
    g.add_argument('--ocr-canvas-size', type=int, default=2560,
                   help='EasyOCR detector canvas; lower uses less VRAM, may miss small bibs (default: 2560)')
    g.add_argument('--half-precision', action='store_true',
                   help='fp16 for person detection and ReID on CUDA')
    g.add_argument('--memory-report', action='store_true',
                   help='Print per-stage peak RAM/VRAM at the end')
    g.add_argument('--no-cache', action='store_true',
                   help='Do not read or write the per-folder detection cache (.bibcache/)')
    g.add_argument('--rebuild-cache', action='store_true',
                   help='Re-detect every image and overwrite its cache entry')
    g.add_argument('--clear-cache', action='store_true',
                   help='Delete .bibcache/ in the given directories and exit')

    # Implement later
    parser.add_argument('--verbose', action='store_true', help='Print the results of each step in the process')
    return parser


def main(argv=None):
    """Main entry point for the application"""
    parser = build_parser()
    args = parser.parse_args(argv)
    start_time = datetime.now()

    if not args.directories and not args.event:
        parser.error("give at least one directory (or --event to re-match an existing event)")
    if args.event:
        if args.overwrite_metadata:
            parser.error("--overwrite-metadata cannot be used with --event (event runs only change "
                         "keywords they added themselves)")
        if args.separate_galleries:
            parser.error("--separate-galleries cannot be used with --event (an event is one race)")
    elif args.event_status or args.event_remove_folder:
        parser.error("--event-status / --event-remove-folder need --event")

    image_dirs = [Path(d) for d in args.directories]
    for d in image_dirs:
        if not d.exists():
            print(f"Error: Directory does not exist: {d}")
            return 1
        if not d.is_dir():
            print(f"Error: Path is not a directory: {d}")
            return 1

    if args.event and (args.event_status or args.event_remove_folder):
        from bib_recognition.event import EventStore, format_status
        if not Path(args.event).exists():
            print(f"Error: event file not found: {args.event}")
            return 1
        event = EventStore(args.event)
        try:
            if args.event_remove_folder:
                from bib_recognition.processor import remove_event_folder
                r = remove_event_folder(event, args.event_remove_folder, write_metadata=not args.no_metadata)
                print(f"Removed {r['photos']} photo(s); our keywords removed from {r['keywords_removed_from']}, "
                      f"left on {r['not_cleaned']} (offline or --no-metadata)")
            print(format_status(event.status()))
        finally:
            event.close()
        return 0

    if args.clear_cache:
        from bib_recognition.cache import DetectionCache
        for d in image_dirs:
            print(f"{'Cleared' if DetectionCache.clear(d) else 'No cache in'} {d}")
        return 0

    from bib_recognition.memory import MemoryMonitor, NullMonitor, format_report
    monitor = MemoryMonitor().start() if args.memory_report else NullMonitor()

    print("Initializing Race Bib Recognition System...")
    print("=" * 60)
    processor = BibRecognitionProcessor(
        min_face_confidence=args.min_face_confidence,
        min_bib_confidence=args.min_bib_confidence,
        bib_range=args.bib_range,
        exclude_bibs=args.exclude_bibs,
        use_reid=not args.no_reid,
        min_person_confidence=args.min_person_confidence,
        face_match_threshold=args.face_match_threshold,
        body_match_threshold=args.body_match_threshold,
        max_rounds=args.max_rounds,
        promote_face_score=args.promote_face_score,
        promote_body_score=args.promote_body_score,
        ocr_canvas_size=args.ocr_canvas_size,
        max_vram_gb=args.max_vram_gb,
        half_precision=args.half_precision,
        use_cache=not args.no_cache,
        rebuild_cache=args.rebuild_cache,
        monitor=monitor,
        leading_zero_misread=args.leading_zero_misread,
        length_tiebreak=not args.no_length_tiebreak,
    )

    run_kwargs = dict(write_metadata=not args.no_metadata,
                      include_all_detected_bibs=not args.only_associated_bibs,
                      overwrite_metadata=args.overwrite_metadata)
    try:
        if args.event:
            from bib_recognition.event import EventStore
            event = EventStore(args.event)
            try:
                results = [processor.process_event(event, image_dirs, write_metadata=not args.no_metadata,
                                                   include_all_detected_bibs=not args.only_associated_bibs)]
            finally:
                event.close()
        elif args.separate_galleries and len(image_dirs) > 1:
            results = []
            for d in image_dirs:
                print(f"\n{'#' * 60}\nDIRECTORY {d} (separate gallery)\n{'#' * 60}")
                processor.reset_gallery()
                results.append(processor.process_directories([d], **run_kwargs))
        else:
            if len(image_dirs) > 1:
                print(f"Processing {len(image_dirs)} directories with one shared gallery "
                      f"(use --separate-galleries for different races)")
            results = [processor.process_directories(image_dirs, **run_kwargs)]

        monitor.stop()
        if args.memory_report:
            print(f"\n{'=' * 60}\nMEMORY\n{'=' * 60}")
            print(format_report(monitor.report(),
                                processor.vram_budget.describe() if processor.vram_budget else None))

        print("\n" + "=" * 60)
        errors = [e for r in results for e in r.get('errors', [])]
        if all(r['success'] for r in results):
            print("✓ Processing completed successfully!")
            print(f"Time elapsed: {datetime.now() - start_time}")
            return 0
        print("⚠ Processing completed with errors")
        for r in results:
            if r.get('message'):
                print(f"  - {r['message']}")
        for error in errors:
            print(f"  - {error}")
        return 1

    except KeyboardInterrupt:
        print("\n\nProcessing interrupted by user (detections so far are cached)")
        return 130

    except Exception as e:
        print(f"\n✗ Fatal error: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == '__main__':
    sys.exit(main())
