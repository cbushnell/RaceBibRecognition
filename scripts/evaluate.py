#!/usr/bin/env python3
"""
Evaluate the pipeline on a local, private image set and produce a review report.

Images are never modified (no metadata is written) and nothing here is committed:
`tests/test_images/` and `eval_output/` are git-ignored.

    uv run python scripts/evaluate.py                       # tests/test_images/ -> eval_output/<timestamp>/
    uv run python scripts/evaluate.py my_photos --bib-range 1000-2000 --compare-no-reid
    uv run python scripts/evaluate.py --labels my_labels.csv --open

Optional ground truth: <image_dir>/labels.csv  (columns: filename,bibs  e.g.  IMG_001.jpg,1234 5678)
The report lets you fill in expected bibs and download labels.csv, so you can build it from the first run.
"""

import argparse
import sys
import webbrowser
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

DEFAULT_IMAGES = REPO_ROOT / "tests" / "test_images"
DEFAULT_OUTPUT = REPO_ROOT / "eval_output"


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("image_dir", nargs="?", type=Path, default=DEFAULT_IMAGES,
                   help=f"Directory of test images (default: {DEFAULT_IMAGES.relative_to(REPO_ROOT)}/)")
    p.add_argument("--labels", type=Path, help="Ground-truth CSV (default: <image_dir>/labels.csv if present)")
    p.add_argument("--out", type=Path, default=DEFAULT_OUTPUT,
                   help=f"Output root (default: {DEFAULT_OUTPUT.relative_to(REPO_ROOT)}/); a timestamped run "
                        f"folder is created inside")
    p.add_argument("--compare-no-reid", action="store_true",
                   help="Also run face-only (--no-reid) and report what body ReID gained/lost")
    p.add_argument("--only-associated-bibs", action="store_true",
                   help="Score only bibs linked to a runner (same as main.py flag)")
    p.add_argument("--open", action="store_true", help="Open the report in a browser when done")

    # Pipeline options (mirror main.py)
    p.add_argument("--min-face-confidence", type=float, default=0.8)
    p.add_argument("--min-bib-confidence", type=float, default=0.5)
    p.add_argument("--min-person-confidence", type=float, default=0.6)
    p.add_argument("--face-match-threshold", type=float, default=0.4)
    p.add_argument("--body-match-threshold", type=float, default=0.3)
    p.add_argument("--bib-range", type=str)
    p.add_argument("--no-reid", action="store_true", help="Evaluate face-only matching")
    p.add_argument("--max-rounds", type=int, default=3)
    p.add_argument("--promote-face-score", type=float, default=0.75)
    p.add_argument("--promote-body-score", type=float, default=0.5)
    p.add_argument("--ocr-canvas-size", type=int, default=2560)
    p.add_argument("--max-vram-gb", type=float)
    p.add_argument("--half-precision", action="store_true")
    p.add_argument("--no-cache", action="store_true", help="Do not read/write <image_dir>/.bibcache")
    p.add_argument("--rebuild-cache", action="store_true", help="Re-detect every image and refresh the cache")
    return p.parse_args(argv)


def predictions(results, include_all):
    from bib_recognition.results import final_bibs

    return {r["image_path"]: final_bibs(r, include_all) for r in results}


def main(argv=None):
    args = parse_args(argv)
    image_dir = args.image_dir.resolve()
    if not image_dir.is_dir():
        print(f"Error: image directory not found: {image_dir}\n"
              f"Put your private test photos in {DEFAULT_IMAGES} (git-ignored) or pass a directory.")
        return 1

    from bib_recognition import evaluation as ev
    from bib_recognition.processor import BibRecognitionProcessor
    from bib_recognition.results import list_images

    image_paths = list_images(str(image_dir))
    if not image_paths:
        print(f"Error: no .jpg/.jpeg/.png images in {image_dir}")
        return 1

    labels_path = args.labels or (image_dir / ev.LABELS_FILE)
    labels = ev.load_labels(labels_path)
    include_all = not args.only_associated_bibs

    started = datetime.now()
    run_id = started.strftime("%Y%m%d-%H%M%S")
    out_dir = args.out.resolve() / run_id
    config = {k: v for k, v in vars(args).items() if k not in ("image_dir", "out", "labels", "open")}

    from bib_recognition.memory import MemoryMonitor

    monitor = MemoryMonitor().start()
    processor = BibRecognitionProcessor(
        min_face_confidence=args.min_face_confidence,
        min_bib_confidence=args.min_bib_confidence,
        bib_range=args.bib_range,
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
    )

    # Read-only: detect (or load from cache) and match, never write metadata.
    records, errors, _ = processor.detect_directories([image_dir])
    results_list, match_stats = processor.match(records)
    results = {r["image_path"]: r for r in results_list}
    predicted = predictions(results_list, include_all)

    baseline_predicted = None
    if args.compare_no_reid and not args.no_reid:
        print("\n" + "=" * 60 + "\nBASELINE (same detections, face-only matching)\n" + "=" * 60)
        processor.reset_gallery()
        processor.match_with_reid = False
        baseline_results, _ = processor.match(records)
        baseline_predicted = predictions(baseline_results, include_all)
    monitor.stop()

    print("\n" + "=" * 60 + "\nBUILDING REPORT\n" + "=" * 60)
    (out_dir / "images").mkdir(parents=True, exist_ok=True)
    images = []
    for idx, path in enumerate(image_paths):
        name = Path(path).name
        expected = labels.get(name)
        if path not in results:
            err = next((e for e in errors if name in e), "processing failed")
            images.append({"file": name, "predicted": {}, "expected": sorted(expected) if expected is not None else None,
                           "score": ev.score_image({}, expected), "runners": [], "ocr": [],
                           "counts": {"faces": 0, "people": 0, "bibs": 0}, "error": err})
            continue
        summary = ev.summarize_result(results[path], predicted[path], expected)
        annotated_name = f"{idx:04d}_{Path(name).stem}.jpg"
        ev.annotate(path, summary).save(out_dir / "images" / annotated_name, quality=88)
        summary["annotated"] = annotated_name
        if baseline_predicted is not None:
            summary["baseline_predicted"] = baseline_predicted.get(path, {})
        images.append(summary)

    baseline = ev.compare_baseline(images) if baseline_predicted is not None else None
    metrics = ev.aggregate(images)
    run = {
        "id": run_id,
        "started": started.isoformat(timespec="seconds"),
        "duration_s": round((datetime.now() - started).total_seconds(), 1),
        "image_dir": str(image_dir),
        "labels": str(labels_path) if labels else None,
        "config": config,
        "match_rounds": match_stats["rounds"],
        "cache": {"cached": processor.stats["cached"], "detected": processor.stats["detected"]},
        "memory": {**monitor.report(),
                   "vram_budget": processor.vram_budget.describe() if processor.vram_budget else None},
    }
    report = ev.write_outputs(out_dir, run, images, metrics, baseline)

    o = metrics["overall"]
    print(f"Images: {metrics['images']}  labelled: {metrics['labelled_images']}  errors: {metrics['errors']}")
    if metrics["labelled_images"]:
        print(f"Exact-match images: {metrics['passed_images']}/{metrics['labelled_images']}  "
              f"precision: {ev._pct(o['precision'])}  recall: {ev._pct(o['recall'])}  F1: {ev._pct(o['f1'])}")
    else:
        print("No labels found -- fill in 'Expected' in the report and download labels.csv to get metrics.")
    for source, d in metrics["by_source"].items():
        print(f"  {source:<10} tagged {d['total']:>4}  precision {ev._pct(d['precision'])}")
    if baseline is not None:
        print(f"vs --no-reid: +{baseline.get('gained', 0)} / -{baseline.get('lost', 0)} bibs "
              f"across {baseline.get('changed_images', 0)} images")
    print(f"Cache: {processor.stats['cached']} cached, {processor.stats['detected']} detected")
    print(f"Peak RAM: {run['memory']['peak_ram_mb']:.0f} MB"
          + (f"  peak VRAM: {run['memory']['peak_vram_mb']:.0f} MB" if run['memory']['peak_vram_mb'] else ""))
    print(f"\nReport: {report}")

    if args.open:
        webbrowser.open(report.as_uri())
    return 0


if __name__ == "__main__":
    sys.exit(main())
