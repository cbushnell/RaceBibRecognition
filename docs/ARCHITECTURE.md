# Architecture

> **Keep this file current.** Any PR that changes the pipeline (`main.py`, `src/**`, `scripts/**`)
> must update these diagrams/tables. CI (`.github/workflows/architecture-doc.yml`) enforces it;
> apply the `skip-arch-doc` label only for changes with no architectural impact.

## Data flow

```mermaid
flowchart TD
    subgraph Input
        IMG[/"Image directory<br/>.jpg .jpeg .png"/]
    end

    subgraph PerImage["Per-image pass — processor.process_image"]
        OCR["BibOCR (ocr.py)<br/>EasyOCR detect → range/confidence filter<br/>→ crop+upscale refine"]
        FACE["FaceDetector (face_detection.py)<br/>InsightFace buffalo_l<br/>bbox + 512-d ArcFace embedding"]
        PERSON["PersonDetector (person_reid.py)<br/>torchvision Faster R-CNN MobileNetV3<br/>person bboxes"]
        REID["ReIDEmbedder (person_reid.py)<br/>OSNet x1.0 / MSMT17<br/>512-d body embedding"]
        ASSOC["associate_people_with_bibs (association.py)<br/>face → person box<br/>bib → torso band, else face proximity"]
        OCR -- "bib boxes + confidence" --> ASSOC
        FACE -- "faces" --> ASSOC
        PERSON -- "person boxes" --> REID
        REID -- "people + embeddings" --> ASSOC
    end

    subgraph Batch["Batch pass — processor.process_directory"]
        GAL["RunnerGallery (gallery.py)<br/>face KNN + body KNN per bib<br/>OCR-confidence relabelling (face only)"]
        RETRO["identify_runner_fused<br/>face ▸ body fallback ▸ fused when both agree<br/>body ratio test rejects look-alikes"]
        META["write_bib_numbers_to_metadata (metadata.py)<br/>IPTC keywords"]
        CLEAN["cleanup_artifacts (metadata.py)<br/>.bak ~ .tmp"]
    end

    IMG --> OCR & FACE & PERSON
    ASSOC -- "runner records<br/>{face?, person?, bib?}" --> GAL
    GAL --> RETRO
    RETRO -- "retroactive bibs<br/>+ match_source" --> META
    ASSOC -- "OCR bibs (all / associated)" --> META
    META --> CLEAN

    PERSON -. "skipped with --no-reid" .- REID
```

## Module dependencies

```mermaid
flowchart LR
    main["main.py (CLI)"] --> processor
    batch["scripts/batch_process.py"] -- "subprocess per dir" --> main
    split["scripts/split_directory.py<br/>(standalone, stdlib)"]
    evalcli["scripts/evaluate.py"] --> processor
    evalcli --> evaluation
    evalcli --> results

    subgraph bib_recognition
        processor --> ocr
        processor --> face_detection
        processor --> person_reid
        processor --> association
        processor --> gallery
        processor --> metadata
        processor --> results
        evaluation --> results
        face_detection --> device
        person_reid --> device
        person_reid --> osnet["models/osnet.py"]
        ocr --> device
        gallery
        association
    end
```

## Modules

| Module | Role | Inputs → Outputs | Key knobs |
|---|---|---|---|
| `main.py` | CLI, argument parsing | argv → exit code | all flags below |
| `processor.py` | Orchestrates per-image and batch passes | image dir → stats, IPTC writes | — |
| `ocr.py` | Bib text detection + refinement | PIL image → quad boxes, labels, confidences | `--min-bib-confidence`, `--bib-range` |
| `face_detection.py` | Face boxes + ArcFace embeddings | PIL image → `[{bbox, confidence, embedding}]` | `--min-face-confidence` |
| `person_reid.py` | Person boxes + OSNet body embeddings | PIL image → `[{bbox, confidence, embedding}]` | `--min-person-confidence`, `--no-reid` |
| `models/osnet.py` | Vendored OSNet architecture (MIT, torchreid) | 256×128 crops → 512-d | — |
| `association.py` | Builds runner records, assigns bibs | faces, people, bibs → records | torso band constants |
| `gallery.py` | Cross-photo identity store + fused matching | records → `(bib, score, source)` | `--face-match-threshold`, `--body-match-threshold` |
| `metadata.py` | IPTC read/write, artifact cleanup | path + bibs → bool | `--no-metadata`, `--overwrite-metadata`, `--only-associated-bibs` |
| `results.py` | Final bibs per image with provenance; image listing (no model imports) | result → `{bib: source}` | `--only-associated-bibs` |
| `evaluation.py` | Metrics vs `labels.csv`, image annotation, HTML report | results + labels → report.html, results.json | — |
| `device.py` | CUDA → MPS → CPU / ONNX provider selection | — | — |
| `scripts/batch_process.py` | Run `main.py` over many dirs | dirs + passthrough args → exit code | `--dirs-file`, `--stop-on-error` |
| `scripts/split_directory.py` | Split / resplit / combine photo folders | dir → `<dir>_N` subdirs | `--per`, `--ext`, `--dry-run` |
| `scripts/evaluate.py` | Local evaluation on private images (read-only, no metadata writes) | `tests/test_images/` → `eval_output/<run>/` | `--compare-no-reid`, `--labels`, pipeline flags |

## Local evaluation

```mermaid
flowchart LR
    TI[/"tests/test_images/*.jpg<br/>(git-ignored)"/] --> P["BibRecognitionProcessor<br/>write_metadata=False"]
    L[/"labels.csv (optional)"/] --> M
    P -- "per-image results" --> F["final_bibs<br/>(results.py)"] --> M["score + aggregate<br/>(evaluation.py)"]
    P -. "--compare-no-reid:<br/>reset gallery, use_reid=False" .-> P2["baseline run"] --> M
    P --> A["annotate"]
    M & A --> R[/"eval_output/&lt;run&gt;/<br/>report.html · results.json · images/"/]
    R -- "reviewer edits Expected →<br/>Download labels.csv" --> L
```

## Matching decision (gallery.identify_runner_fused)

| Face match (< face thr) | Body match (< body thr, passes ratio test) | Result |
|---|---|---|
| ✔ bib A | ✔ bib A | A, `fused`, score = face_norm × body_norm |
| ✔ bib A | ✘ | A, `face` |
| ✘ / no face | ✔ bib B | B, `body` |
| ✔ bib A | ✔ bib B | lower normalized distance wins |
| ✘ | ✘ | no match |

Body embeddings describe clothing, so they are only valid within one race/session; the gallery is
rebuilt for every `process_directory` run.
