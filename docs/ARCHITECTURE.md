# Architecture

> **Keep this file current.** Any PR that changes the pipeline (`main.py`, `src/**`, `scripts/**`)
> must update these diagrams/tables. CI (`.github/workflows/architecture-doc.yml`) enforces it;
> apply the `skip-arch-doc` label only for changes with no architectural impact.

## Data flow

```mermaid
flowchart TD
    subgraph Input
        IMG[/"One or more photo folders<br/>.jpg .jpeg .png<br/>(shared gallery unless --separate-galleries)"/]
    end

    subgraph Detect["1 · Detect — processor.detect_directories (one decoded image alive at a time)"]
        CACHE[("&lt;folder&gt;/.bibcache/detections.sqlite<br/>cache.py · keyed by filename + size + mtime + detection config")]
        OCR["BibOCR (ocr.py)<br/>EasyOCR detect (canvas --ocr-canvas-size) → range/confidence filter<br/>→ crop+upscale refine (never shortens a reading or adds a leading zero;<br/>--leading-zero-misread: any confident non-zero-led re-read replaces a zero-led one)"]
        FACE["FaceDetector (face_detection.py)<br/>InsightFace buffalo_l: detection + recognition only<br/>bbox + float32 ArcFace embedding"]
        PERSON["PersonDetector (person_reid.py)<br/>Faster R-CNN MobileNetV3, score ≥ 0.3"]
        REID["ReIDEmbedder (person_reid.py)<br/>OSNet x1.0 / MSMT17 → float32 body embedding"]
        REC["Detection record (no pixels)<br/>boxes · confidences · OCR text · embeddings"]
        OCR --> REC
        FACE --> REC
        PERSON --> REID --> REC
    end

    subgraph Match["2–3 · Associate + match — processor.match"]
        EXCL["results.without_bibs<br/>drop --exclude-bibs numbers (e.g. years)<br/>also from cached / event records"]
        ASSOC["associate_people_with_bibs (association.py)<br/>current thresholds · face → person · bib → torso, else face proximity"]
        GAL["RunnerGallery (gallery.py)<br/>face KNN + body KNN per bib (ratio test; near-tie → strictly longer bib, --no-length-tiebreak)<br/>append-only: every OCR-read bib keeps its own entry (look-alikes never relabel or remove a bib)"]
        PARTIAL["resolve_partial_reads (matching.py)<br/>fragment bib (338) on a runner who looks like a longer bib's runner (3384) → relabel to full bib<br/>--leading-zero-misread: 0857 → 3857 if same runner, else dropped (runner matched by face/body)"]
        ROUNDS["run_match_rounds (matching.py)<br/>identify_runner_fused per round<br/>promote confident matches → next round (--max-rounds)"]
    end

    subgraph Write["4 · Metadata — processor.write_metadata"]
        META["write_bib_numbers_to_metadata (metadata.py)<br/>IPTC keywords via results.final_bibs<br/>_open_iptc: ignore blind-scan junk when no real IPTC record; drop oversized binary datasets"]
        CLEAN["cleanup_artifacts (metadata.py)"]
    end

    IMG --> CACHE
    CACHE -- "hit" --> REC
    CACHE -- "miss: decode image" --> OCR & FACE & PERSON
    REC -- "store" --> CACHE
    REC --> EXCL --> ASSOC
    ASSOC -- "runner records {face?, person?, bib?}" --> PARTIAL --> GAL
    GAL --> ROUNDS
    ROUNDS -- "retroactive bibs + source + round" --> META
    ASSOC -- "OCR bibs" --> META
    META -- "touch (re-stamp size/mtime)" --> CACHE
    META --> CLEAN

    subgraph Mem["Memory controls (device.py · memory.py)"]
        BUDGET["VRAM budget: --max-vram-gb or auto (free − 10%)<br/>onnxruntime 25% (gpu_mem_limit, kSameAsRequested)<br/>torch 75% (per-process fraction)"]
        OOM["OOM fallback: empty cache → retry with half OCR canvas / ReID batch"]
        MON["MemoryMonitor: RSS (psutil) + device VRAM (NVML) per stage"]
    end
    BUDGET -.-> FACE & OCR & PERSON & REID
    OOM -.-> OCR
    MON -.-> Detect & Match & Write
```

## Module dependencies

```mermaid
flowchart LR
    main["main.py (CLI)"] --> processor
    batch["scripts/batch_process.py"] -- "one call, all dirs<br/>(or per dir with --separate-galleries)" --> main
    split["scripts/split_directory.py<br/>(standalone, stdlib; skips .bibcache)"]
    evalcli["scripts/evaluate.py"] --> processor
    evalcli --> evaluation
    evalcli --> results
    bench["scripts/benchmark_memory.py"] --> processor
    bench --> memory

    subgraph bib_recognition
        processor --> ocr
        processor --> face_detection
        processor --> person_reid
        processor --> association
        processor --> gallery
        processor --> matching
        processor --> cache
        processor --> memory
        processor --> metadata
        processor --> results
        processor --> device
        processor --> event
        processor --> identity
        event --> cache
        event --> identity
        matching --> gallery
        evaluation --> results
        face_detection --> device
        person_reid --> device
        person_reid --> osnet["models/osnet.py"]
        ocr --> device
    end
```

## Modules

| Module | Role | Inputs → Outputs | Key knobs |
|---|---|---|---|
| `main.py` | CLI, argument parsing | argv → exit code | all flags below |
| `processor.py` | Stages: detect (cached) → exclude numbers → associate → match rounds → metadata | dirs → stats, IPTC writes | `--separate-galleries`, `--exclude-bibs` |
| `cache.py` | Per-folder sqlite detection cache, no pixels, no pickle | path ↔ record | `--no-cache`, `--rebuild-cache`, `--clear-cache` |
| `ocr.py` | Bib text detection + refinement (`is_degraded_reading`: refinement never shortens a reading or adds a leading zero) | RGB array → quad boxes, labels, confidences | `--min-bib-confidence`, `--bib-range`, `--ocr-canvas-size`, `--leading-zero-misread` |
| `face_detection.py` | Face boxes + ArcFace embeddings (det + rec models only) | RGB array → `[{bbox, confidence, embedding}]` | `--min-face-confidence` (applied in association) |
| `person_reid.py` | Person boxes + OSNet body embeddings | PIL image → `[{bbox, confidence, embedding}]` | `--min-person-confidence` (applied in association), `--no-reid`, `--half-precision` |
| `models/osnet.py` | Vendored OSNet architecture (MIT, torchreid) | 256×128 crops → 512-d | — |
| `association.py` | Builds runner records, assigns bibs | faces, people, bibs → records | torso band constants |
| `gallery.py` | Cross-photo identity store (append-only per bib: a look-alike never relabels or removes another bib) + fused matching; body near-ties go to a strictly longer bib (`_break_length_tie`) | records → `(bib, score, source)` | `--face-match-threshold`, `--body-match-threshold`, `--no-length-tiebreak` |
| `event.py` | Event file (sqlite): every photo's record + location, desired/synced/owned tags, folders, runs | records ↔ event | `--event`, `--event-status`, `--event-remove-folder` |
| `identity.py` | Stable photo key from EXIF capture data + filename + size; survives IPTC writes and moves | path → key | — |
| `matching.py` | Partial-read resolution (fragment → full bib when face/body match; zero-led reads resolved or dropped), then iterative retroactive rounds with conservative promotion | runners + gallery → matches per round | `--max-rounds`, `--promote-face-score`, `--promote-body-score`, `--leading-zero-misread` |
| `memory.py` | RSS / NVML / torch peak tracking per stage; host memory release | — | `--memory-report` |
| `device.py` | CUDA → MPS → CPU; VRAM budget split; onnxruntime provider options; OOM detection | — | `--max-vram-gb` |
| `metadata.py` | IPTC read/write via `_open_iptc` (ignores iptcinfo3's blind-scan matches when the JPEG has no real 0x0404 IPTC resource; drops oversized binary datasets so a re-save repairs files), `update_bib_keywords` (add/remove specific keywords only), `repair_iptc`, artifact cleanup | path + bibs → bool / (added, removed) | `--no-metadata`, `--overwrite-metadata`, `--only-associated-bibs` |
| `results.py` | Final bibs per image with provenance; `without_bibs` drops excluded numbers at matching time; image listing (no model imports) | result → `{bib: source}` | `--only-associated-bibs`, `--exclude-bibs` |
| `evaluation.py` | Metrics vs `labels.csv`, annotation (reopens images), HTML report incl. memory + rounds | results + labels → report.html, results.json | — |
| `scripts/batch_process.py` | Run `main.py` over many dirs | dirs + passthrough args → exit code | `--separate-galleries`, `--dirs-file` |
| `scripts/split_directory.py` | Split / resplit / combine photo folders | dir → `<dir>_N` subdirs | `--per`, `--ext`, `--dry-run` |
| `scripts/evaluate.py` | Local evaluation on private images (read-only) | `tests/test_images/` → `eval_output/<run>/` | `--compare-no-reid`, `--labels`, pipeline flags |
| `scripts/benchmark_memory.py` | RAM slope / stage peaks / VRAM on synthetic photos | N synthetic images → report | `--compare-old`, `--cache`, `--max-vram-gb` |

## Events: batches of the same race over time

```mermaid
flowchart TD
    NEW[/"New folder(s)<br/>e.g. photographer B"/] -- "detect (folder .bibcache)" --> KEY["photo_key (identity.py)<br/>EXIF + filename + size"]
    KEY -- "new / relocated / refreshed" --> EV[("race.bibevent (event.py)<br/>records + embeddings for every photo<br/>desired · synced · owned tags")]
    EV -- "all records, incl. offline folders" --> MATCH["processor.match<br/>one gallery for the whole event + rounds"]
    MATCH -- "final_bibs per photo" --> DES["set desired tags"]
    DES --> SYNC{"desired ≠ synced?"}
    SYNC -- "reachable" --> WRITE["update_bib_keywords<br/>add desired − synced<br/>remove owned − desired"]
    SYNC -- "offline" --> PEND["pending until the photo is reachable<br/>(stored path, or found by key in a folder passed later)"]
    WRITE -- "commit per photo" --> EV
    WRITE -- "touch" --> CACHE[(".bibcache")]
```

Keyword ownership: `owned_tags` holds only keywords the pipeline added to a photo that it did not
already have. Event runs remove keywords only from that set, so user keywords (and tags written by
earlier non-event runs) are never removed. A keyword the user deletes is not re-added unless the
desired tags change again.

Crash safety: the event is committed after each photo's keywords are written, so a run killed mid-sync keeps
ownership of every keyword it already wrote, and a re-run continues with the remaining photos. Detection is
resumable too, through the per-photo `.bibcache` entries.

## Memory model

| Resource | What uses it | Bound |
|---|---|---|
| Host RAM, retained | ~6 KB per image after detection (measured; was ~69 MB at 24 MP when results kept the decoded image) | Flat in image count |
| Host RAM, per-image peak | One decoded image + model activations; CPU-only at 24 MP measured +4.9 GB in OCR, ~+2–2.8 GB in other stages | Transient; `--ocr-canvas-size` is the main lever |
| Host RAM, models | EasyOCR, InsightFace (2 models), Faster R-CNN, OSNet | ~1.3 GB |
| GPU VRAM | torch caching allocator (EasyOCR, Faster R-CNN, OSNet) + onnxruntime CUDA arena (InsightFace) + per-image activations | `--max-vram-gb` or auto; split 25% onnxruntime / 75% torch; OOM → smaller OCR canvas |

## Local evaluation

```mermaid
flowchart LR
    TI[/"tests/test_images/*.jpg<br/>(git-ignored)"/] --> D["detect_directories<br/>(cache in tests/test_images/.bibcache)"]
    L[/"labels.csv (optional)"/] --> M
    D -- "records" --> MT["match()"] --> F["final_bibs<br/>(results.py)"] --> M["score + aggregate<br/>(evaluation.py)"]
    D -. "--compare-no-reid:<br/>same records, match_with_reid=False" .-> MB["match() baseline"] --> M
    D --> A["annotate (reopens each image)"]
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

Promotion between rounds: `face`/`fused` matches with score ≤ `--promote-face-score` add their face (and
body) embedding; `body` matches need score ≤ `--promote-body-score` and add only their body embedding.
Promoted embeddings are appended under the matched bib; no gallery entry ever relabels or removes another bib.
A runner whose own bib was read is never re-matched, so a visible bib is always tagged on its photo.

Body embeddings describe clothing, so they are only valid within one race: folders passed together
share one gallery and are treated as the same race (`--separate-galleries` otherwise).
