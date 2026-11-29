# Race Bib Recognition

Automated race bib number detection and tagging system using computer vision and OCR.

## Features

- **OCR Detection**: Uses EasyOCR for text detection and bib number recognition
- **Face Recognition**: InsightFace for detecting and matching runners across multiple photos
- **Body Re-Identification**: torchvision person detection + OSNet ReID embeddings as a fallback when a face is hidden, turned away, or only matches weakly
- **Confidence Tracking**: Automatically updates bib numbers based on confidence scores
- **Metadata Tagging**: Writes bib numbers to IPTC keywords for easy photo organization
- **Retroactive Identification**: Identifies runners in photos without visible bibs using face matching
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
```bash
python main.py /path/to/photos --bib-range 3000-4000
```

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

Replaces the old `process_directories.ps1`. Any option not listed below is forwarded to `main.py`:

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
│   └── split_directory.py           # Split / resplit / combine photo folders
├── src/
│   └── bib_recognition/
│       ├── ocr.py                   # OCR and text detection using EasyOCR
│       ├── face_detection.py        # Face detection + embeddings (InsightFace)
│       ├── person_reid.py           # Person detection + body ReID embeddings
│       ├── models/osnet.py          # Vendored OSNet architecture (MIT)
│       ├── association.py           # Face / person / bib association
│       ├── gallery.py               # Runner tracking + fused face/body matching
│       ├── metadata.py              # IPTC metadata operations
│       ├── device.py                # CUDA / MPS / CPU selection
│       └── processor.py             # Main processing pipeline
├── docs/ARCHITECTURE.md             # Pipeline + module diagrams (update on every PR)
├── tests/
├── pyproject.toml
└── README.md
```

## How It Works

1. **OCR Detection**: Scans each image for text regions and identifies bib numbers
2. **Face Detection**: Detects faces in the image using InsightFace
3. **Person Detection + ReID**: Detects people and computes a full-body appearance embedding (OSNet)
4. **Association**: Links each face to its person box, then assigns bibs to a person's torso
   (falling back to proximity below the face). Runners with no visible face can still own a bib.
5. **Gallery Building**: Builds a gallery of known runners with face and body embeddings
6. **Retroactive Identification**: Identifies runners whose bibs weren't visible. Uses face first, body
   ReID when the face is missing or only matches weakly, and a combined score when both agree.
7. **Metadata Writing**: Writes all detected bib numbers to IPTC keywords
8. **Cleanup**: Removes temporary backup files

Body embeddings describe clothing, so they only work within a single race/session (the gallery is
rebuilt on every run).

## Output

- **Exit Code**: Returns 0 on success, 1 on error
- **Metadata**: Bib numbers written to IPTC keywords field
- **Statistics**: Prints summary of processed images, identified runners, and errors

## Requirements

- Python 3.10–3.13
- CUDA-compatible GPU (optional, for faster processing)
- Sufficient disk space for model weights (~2-3GB)

## Notes

- First run downloads model weights: InsightFace `buffalo_l`, EasyOCR, torchvision Faster R-CNN, and
  OSNet from Hugging Face (`kaiyangzhou/osnet`)
- Processing time depends on image count and hardware
- Backup files (.bak) are created before modifying image metadata
- All detected bib numbers are tagged by default, even if not associated with a face

## Development

```bash
uv run pytest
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

## License

See LICENSE file for details.
