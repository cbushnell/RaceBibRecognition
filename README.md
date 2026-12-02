# Race Bib Recognition

Automated race bib number detection and tagging system using computer vision and OCR.

## Features

- **OCR Detection**: Uses EasyOCR for text detection and bib number recognition
- **Face Recognition**: InsightFace for detecting and matching runners across multiple photos
- **Body Re-Identification**: torchvision person detection + OSNet ReID embeddings as a fallback when a face is hidden, turned away, or only matches weakly
- **Visible bibs always win**: a bib read in a photo is always tagged there; a look-alike runner never relabels or removes another bib (both stay in the gallery)
- **Metadata Tagging**: Writes bib numbers to IPTC keywords for easy photo organization
- **Retroactive Identification**: Identifies runners in photos without visible bibs, in repeated rounds so
  matches can chain across photos
- **Detection Cache**: Per-folder cache, so re-runs skip detection, interrupted runs resume, and thresholds
  can be re-tuned in seconds
- **Bounded Memory**: Host RAM stays flat as photo count grows; the GPU memory budget is detected automatically or set with `--max-vram-gb`
- **Automatic Cleanup**: Removes temporary artifact files after processing
- **Cross-platform**: Windows, macOS and Linux (CUDA → Apple MPS/CoreML → CPU selected automatically)

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the pipeline and module diagrams.

## Installation

1. Clone the repository
2. Install dependencies (recommended: [uv](https://docs.astral.sh/uv/)):

```bash
uv sync
```

or with pip:

```bash
pip install -r requirements.txt
```

On Windows/Linux `uv sync` installs CUDA builds of PyTorch and `onnxruntime-gpu` (which fall back to CPU
if no GPU is present). On macOS it installs the standard wheels and uses Apple MPS / CoreML.

## Usage

### Basic Usage

Process all images in a directory:

```bash
python main.py /path/to/race/photos
```

Process several folders of **the same race** together. They share one runner gallery, so a bib seen in
one folder can tag the same runner in another:

```bash
python main.py race/part_0 race/part_1 race/part_2
```

> Body re-identification relies on clothing, so only group folders from the same race. For different races
> use `--separate-galleries` or run them separately.

With bounded memory you no longer need to split large races into folders of about 200 photos. A whole race can go
in a single folder.

### Advanced Options

### Confidence Thresholds

**`--min-face-confidence`** (default: `0.8`)
- Minimum confidence score required for face detection

```bash
python main.py /path/to/photos --min-face-confidence 0.9
```

**`--min-bib-confidence`** (default: `0.5`)
- Minimum confidence score required for bib number detection

```bash
python main.py /path/to/photos --min-bib-confidence 0.7
```

#### Metadata Options

**`--no-metadata`**
- Skip writing bib numbers to image IPTC metadata

```bash
python main.py /path/to/photos --no-metadata
```

**`--overwrite-metadata`**
- Replace existing IPTC keywords instead of appending to them
- Default behavior is to append, preserving existing keywords

```bash
python main.py /path/to/photos --overwrite-metadata
```

**`--only-associated-bibs`**
- Only write bib numbers that are associated with detected faces
- Excludes standalone bib numbers found in the background
- Useful when you only want to tag bibs of people in the photo
```bash
python main.py /path/to/photos --only-associated-bibs
```

**`--bib-range`**
- Filter bib numbers to only include those within a specific range
- Format: `start-end` (e.g., `3000-4000`)
- Useful for races with multiple categories or divisions
- A wide range (e.g. `0-9999` for 1–4 digit bibs) also admits partial reads of half-hidden bibs ("338"
  for "3384"). A fragment is relabelled to the full bib when that runner's face or body matches the
  full bib's runner, so the same person is not split across two numbers; real short bibs are kept.
```bash
python main.py /path/to/photos --bib-range 3000-4000
```

**`--exclude-bibs`**
- Comma-separated numbers that are never treated as bibs, such as the year printed on every bib or banner
- Applied at matching time, so changing it needs no re-detection and also cleans up an existing event
```bash
python main.py /path/to/photos --bib-range 1000-9999 --exclude-bibs 2025,2026
```

**`--leading-zero-misread`**
- For races whose bibs are never zero-padded: a reading that starts with 0 is treated as a misread first digit
- The close-up re-read takes any confident reading without the leading zero; failing that, "0857" becomes
  "3857" if that runner looks like 3857's runner, otherwise the reading is dropped and the runner is
  matched by face/body. Zero-led numbers are never tagged as read.
- Off by default. Turning it on re-detects once (the close-up re-read changes).

#### Re-identification Options

**`--no-reid`**
- Disable person detection and body ReID; match runners by face only (faster)

**`--min-person-confidence`** (default: `0.6`)
- Minimum confidence for a person (body) detection

**`--face-match-threshold`** (default: `0.4`)
- Maximum face embedding cosine distance for a gallery match

**`--body-match-threshold`** (default: `0.3`)
- Maximum body ReID cosine distance for a gallery match. Lower is stricter. Body matches are also
  rejected when two different bibs look almost equally similar.

```bash
python main.py /path/to/photos --body-match-threshold 0.25
```

#### Matching rounds

**`--no-length-tiebreak`**
- By default, when a runner looks almost equally like two bibs by clothing (within 10%), the match goes to
  the bib that is strictly longer than every other near-tied bib ("3827" over "7"), since a short read is
  often part of a longer bib. Equal-length ties (e.g. teammates in identical shirts) are still rejected.
  This flag rejects every near-tie instead.

**`--max-rounds`** (default: `3`)
- After the first retroactive pass, confident matches are added to the gallery and matching runs again, so
  a runner seen only from behind can be reached through a side view that matched their bib photo.
  `1` restores the single-pass behaviour.

**`--promote-face-score`** (default: `0.75`) and **`--promote-body-score`** (default: `0.5`)
- How confident a match must be (normalized distance, lower is stricter) before it seeds the next round.
  Body-only matches use the stricter threshold and add only their body embedding. Promoted matches never
  relabel a bib read by OCR.

**`--separate-galleries`**
- Match each folder on its own instead of sharing one gallery across all folders.

#### Memory and cache

**`--max-vram-gb`** (default: auto)
- GPU memory budget. By default it is the free VRAM at start-up minus 10%, so nothing assumes a particular
  GPU. The budget is split between InsightFace (onnxruntime, 25%) and the torch models (75%). If an image
  still runs out of GPU memory, it is retried with a smaller OCR canvas instead of crashing.

**`--ocr-canvas-size`** (default: `2560`)
- Working size of EasyOCR's text detector, which is the largest per-image GPU cost. Lower values use less VRAM
  but may miss small bibs. Check the effect with `scripts/evaluate.py`.

**`--half-precision`**
- Runs person detection and ReID in fp16 on CUDA, using less VRAM.

**`--memory-report`**
- At the end, prints the peak RAM and VRAM for each stage (OCR, faces, people, ReID, matching, metadata).

**Detection cache:** results are stored in `<folder>/.bibcache/`, with no pixels, a few KB per photo.
Re-runs with different matching thresholds (`--min-face-confidence`, `--face-match-threshold`,
`--max-rounds` and so on) skip detection entirely. Writing metadata keeps the cache valid. Changing
`--bib-range`, `--min-bib-confidence`, `--ocr-canvas-size` or ReID on/off triggers re-detection automatically.

- `--no-cache`: don't read or write the cache
- `--rebuild-cache`: re-detect everything
- `--clear-cache`: delete `.bibcache/` from the given folders and exit

#### Adding photos to an event later

When photos of the same race arrive in batches (for example a second photographer delivers a week
later), keep an **event file**:

```bash
python main.py --event races/trot-2025.bibevent photographer_a     # first batch: tagged as usual
python main.py --event races/trot-2025.bibevent photographer_b     # later batch
```

The second run detects only the new folder, then re-matches **every photo in the event**. Runners from A
can tag photos in B, and B's photos (say, a bib that was hidden in A) can add tags to A's photos, which are
updated automatically. You don't need to pass A again.

- **Only the tool's own keywords change.** The event remembers which keywords it added to each photo and
  only ever removes those. Your own keywords are never touched.
- **Offline folders still count.** The event stores each photo's detections and embeddings (no pixels), so
  a moved, unplugged or delivered folder still helps match new photos. Its tag changes are queued; pass the
  folder again, at any path, and the queued changes are applied. Moved photos are recognised by their EXIF
  capture data.
- `python main.py --event race.bibevent` with no folders re-matches and applies queued updates.
- `--event-status` lists folders (online or offline), photo counts and pending updates.
- `--no-metadata` with `--event` is a dry run: it prints exactly what would change.
- `--event-remove-folder DIR` takes a folder out of the event and removes the tool's keywords from its photos.
- Use one event per race. `--overwrite-metadata` and `--separate-galleries` can't be combined with `--event`.

#### Combining Options

You can combine multiple options together:
```bash
python main.py /path/to/photos \
  --min-face-confidence 0.9 \
  --min-bib-confidence 0.7 \
  --only-associated-bibs \
  --bib-range 1000-2000 \
  --overwrite-metadata
```

### Batch processing several directories

Replaces the old `process_directories.ps1`. By default every folder goes to **one** `main.py` run with a
shared gallery. Add `--separate-galleries` to process each folder in its own run instead. Any other option is
forwarded to `main.py`:

```bash
uv run python scripts/batch_process.py photos/part_0 photos/part_1 \
  --min-face-confidence 0.6 --min-bib-confidence 0.45 --overwrite-metadata --bib-range 0-10000

# or list directories in a file (one per line, # comments allowed)
uv run python scripts/batch_process.py --dirs-file dirs.txt --bib-range 0-10000
```

### Splitting / combining large photo folders

Replaces the old `split_directory.ps1`:

```bash
python scripts/split_directory.py split   photos --per 200   # photos/photos_0, photos_1, ...
python scripts/split_directory.py resplit photos --per 500   # redistribute existing subfolders
python scripts/split_directory.py combine photos             # move everything back
```

Add `--yes` to skip the confirmation prompt, `--dry-run` to preview, and `--ext ""` to include all file types.

### Help

```bash
python main.py --help
```

## Project Structure

```
RaceBibRecognition/
├── main.py                          # CLI entry point
├── scripts/
│   ├── batch_process.py             # Run main.py over many directories
│   ├── split_directory.py           # Split / resplit / combine photo folders
│   ├── evaluate.py                  # Local evaluation report on private photos
│   └── benchmark_memory.py          # RAM / VRAM benchmark on synthetic photos
├── src/
│   └── bib_recognition/
│       ├── ocr.py                   # OCR and text detection using EasyOCR
│       ├── face_detection.py        # Face detection + embeddings (InsightFace)
│       ├── person_reid.py           # Person detection + body ReID embeddings
│       ├── models/osnet.py          # Vendored OSNet architecture (MIT)
│       ├── association.py           # Face / person / bib association
│       ├── gallery.py               # Runner tracking + fused face/body matching
│       ├── matching.py              # Iterative retroactive matching rounds
│       ├── cache.py                 # Per-folder detection cache (.bibcache/)
│       ├── memory.py                # RAM / VRAM measurement
│       ├── metadata.py              # IPTC metadata operations
│       ├── device.py                # CUDA / MPS / CPU selection + VRAM budget
│       └── processor.py             # Main processing pipeline
├── docs/ARCHITECTURE.md             # Pipeline + module diagrams (update on every PR)
├── tests/
├── pyproject.toml
└── README.md
```

## Requirements

- Python 3.10–3.13
- CUDA-compatible GPU (optional, for faster processing)
- Sufficient disk space for model weights (~2-3GB). They download on first run: InsightFace `buffalo_l`,
  EasyOCR, torchvision Faster R-CNN, and OSNet from Hugging Face (`kaiyangzhou/osnet`)
- Write access to the photo folders: `.bak` backups are created while writing IPTC metadata (and removed
  afterwards), and the detection cache is stored in `.bibcache/`


## Development

```bash
uv run pytest
```

### Memory benchmark

Generates large synthetic photos, never yours, and measures retained RAM per image, per-stage peaks and
(on CUDA hosts) device VRAM:

```bash
uv run python scripts/benchmark_memory.py --n 30 --compare-old --cache
uv run python scripts/benchmark_memory.py --n 20 --max-vram-gb 6   # check a tight GPU budget holds
```

### Evaluating on your own photos (kept local)

Put photos in `tests/test_images/`, which is git-ignored except for its README, and run:

```bash
uv run python scripts/evaluate.py --bib-range 1000-9999 --compare-no-reid --open
```

This runs the full pipeline without touching the images, then writes `eval_output/<timestamp>/report.html`
(also git-ignored). The report has:

- each photo annotated with person, face and bib boxes, runner→bib links, and the final tag with its source
  (`associated`, `ocr`, `face`, `body`, `fused`)
- a per-runner table (confidences, how the bib was assigned, match score) and the raw OCR readings
- precision, recall and F1 overall and per source, when `tests/test_images/labels.csv` exists
- with `--compare-no-reid`, which bibs body ReID gained or lost compared with face-only matching
- an **Expected** field on each image and a **Download labels.csv** button, so you can build ground truth
  from the first run

See [tests/test_images/README.md](tests/test_images/README.md) for the labels format.

Every PR that changes `main.py`, `src/` or `scripts/` must update `docs/ARCHITECTURE.md`. CI enforces this
(add the `skip-arch-doc` label for changes with no architectural impact).
