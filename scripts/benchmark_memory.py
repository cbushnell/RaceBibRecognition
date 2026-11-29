#!/usr/bin/env python3
"""
Memory benchmark on synthetic photos (never touches your own images).

Generates N large synthetic race photos (scikit-image sample image + drawn bib) in a temp folder,
runs detection, and reports:
  - retained memory per image, measured directly from what the results hold (deterministic)
  - the process RSS band and its per-image slope with standard error. RSS includes memory the
    allocator has freed but not returned to the OS, so on macOS especially it swings by GBs per
    image; a slope within ~2 standard errors of zero is noise, not retention
  - per-stage peak RAM and, on CUDA hosts, device-wide VRAM (NVML) and torch peaks
  - the VRAM budget in force and any out-of-memory fallbacks
  - optionally the old behaviour (decoded image kept per result) and cold vs warm cache timing

    uv run python scripts/benchmark_memory.py --n 30 --compare-old
    uv run python scripts/benchmark_memory.py --n 20 --max-vram-gb 6 --cache   # on a CUDA host
"""

import argparse
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))


def make_images(folder, n, width, height):
    from PIL import Image, ImageDraw, ImageFont
    from skimage import data

    base = Image.fromarray(data.astronaut()).resize((width, height), Image.BICUBIC)
    font = ImageFont.load_default(size=max(16, height // 40))
    paths = []
    for i in range(n):
        img = base.copy()
        draw = ImageDraw.Draw(img)
        # Bib about 6% of the frame width, typical for a runner filling ~1/3 of a race photo
        bx, by = int(width * 0.30), int(height * 0.65)
        draw.rectangle([bx, by, bx + width // 16, by + height // 28], fill="white")
        draw.text((bx + width // 50, by), str(1000 + i), fill="black", font=font)
        path = Path(folder) / f"synthetic_{i:03d}.jpg"
        img.save(path, quality=90)
        paths.append(str(path))
    return paths


def rss_mb():
    import psutil

    return psutil.Process().memory_info().rss / 2 ** 20


def retained_bytes(record):
    """Bytes a result keeps alive: embeddings + small fields (+ the decoded image in old mode)."""
    import json

    total = 0
    for group in ("faces", "people"):
        for item in record.get(group, []):
            emb = item.get("embedding")
            if emb is not None:
                total += np.asarray(emb).nbytes
    small = {k: v for k, v in record.items() if k not in ("faces", "people", "_image")}
    total += len(json.dumps(small, default=str))
    img = record.get("_image")
    if img is not None:
        total += img.width * img.height * len(img.getbands())
    return total


def slope_with_stderr(samples, start):
    ys = np.asarray(samples[start:], dtype=float)
    xs = np.arange(len(ys), dtype=float)
    if len(ys) < 3:
        return float("nan"), float("nan")
    slope, intercept = np.polyfit(xs, ys, 1)
    resid = ys - (slope * xs + intercept)
    stderr = np.sqrt(np.sum(resid ** 2) / (len(ys) - 2) / np.sum((xs - xs.mean()) ** 2))
    return float(slope), float(stderr)


def run_detection(processor, paths, keep_images, label):
    from PIL import Image

    from bib_recognition.memory import release_host_memory

    records, samples = [], []
    t0 = time.perf_counter()
    for i, path in enumerate(paths, 1):
        record = processor.detect(path)
        if keep_images:  # reproduce the old pipeline, which kept each decoded image in its result
            img = Image.open(path)
            img.load()
            record["_image"] = img
        records.append(record)
        release_host_memory()
        samples.append(rss_mb())
        print(f"  [{label}] {i}/{len(paths)}  RSS {samples[-1]:.0f} MB")
    seconds = time.perf_counter() - t0

    retained = sum(retained_bytes(r) for r in records) / len(records) / 2 ** 20
    return records, samples, retained, seconds


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n", type=int, default=30, help="Number of synthetic images (default 30)")
    p.add_argument("--width", type=int, default=6000)
    p.add_argument("--height", type=int, default=4000)
    p.add_argument("--compare-old", action="store_true", help="Also measure the old keep-the-image behaviour")
    p.add_argument("--cache", action="store_true", help="Measure cold vs warm detection cache")
    p.add_argument("--no-reid", action="store_true")
    p.add_argument("--max-vram-gb", type=float)
    p.add_argument("--ocr-canvas-size", type=int, default=2560)
    p.add_argument("--half-precision", action="store_true")
    p.add_argument("--keep", action="store_true", help="Keep the temp folder")
    args = p.parse_args(argv)

    from bib_recognition.memory import MemoryMonitor, format_report, release_host_memory
    from bib_recognition.processor import BibRecognitionProcessor

    tmp = Path(tempfile.mkdtemp(prefix="bib-bench-"))
    try:
        print(f"Generating {args.n} synthetic {args.width}x{args.height} images in {tmp} ...")
        paths = make_images(tmp, args.n, args.width, args.height)

        monitor = MemoryMonitor().start()
        processor = BibRecognitionProcessor(
            min_face_confidence=0.5, bib_range="1000-9999", use_reid=not args.no_reid,
            max_vram_gb=args.max_vram_gb, ocr_canvas_size=args.ocr_canvas_size,
            half_precision=args.half_precision, use_cache=False, monitor=monitor)
        after_models = rss_mb()

        results = {}
        records, samples, retained, secs = run_detection(processor, paths, keep_images=False, label="new")
        results["new"] = (samples, retained, secs)
        del records

        if args.compare_old:
            release_host_memory()
            records, samples, retained, secs = run_detection(processor, paths, keep_images=True, label="old")
            results["old"] = (samples, retained, secs)
            del records

        cache_times = None
        if args.cache:
            processor.use_cache = True
            t0 = time.perf_counter()
            processor.detect_directories([str(tmp)])
            cold = time.perf_counter() - t0
            t0 = time.perf_counter()
            processor.detect_directories([str(tmp)])
            warm = time.perf_counter() - t0
            cache_times = (cold, warm)

        monitor.stop()

        print("\n" + "=" * 60 + "\nRESULTS\n" + "=" * 60)
        print(f"RSS after model load: {after_models:.0f} MB")
        for mode, (samples, retained, secs) in results.items():
            start = min(4, max(0, len(samples) - 3))
            slope, err = slope_with_stderr(samples, start)
            verdict = "not significant" if abs(slope) < 2 * err else "significant"
            print(f"{mode:>4}: retained by results {retained * 1024:.1f} KB/image (measured)  |  "
                  f"RSS band {min(samples):.0f}-{max(samples):.0f} MB, slope {slope:+.0f} ± {err:.0f} MB/image "
                  f"({verdict})  |  {secs / len(samples):.1f} s/image")
        if cache_times:
            print(f"cache: cold {cache_times[0]:.1f} s, warm {cache_times[1]:.2f} s for {args.n} images")
        budget = processor.vram_budget.describe() if processor.vram_budget else None
        if budget is None:
            print("VRAM: no CUDA device (RAM-only measurement)")
        print()
        print(format_report(monitor.report(), budget))
        print(f"\nOOM fallbacks: {processor.stats['oom_fallbacks']}")
        return 0
    finally:
        if args.keep:
            print(f"Kept {tmp}")
        else:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
