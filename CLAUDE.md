# RaceBibRecognition

- Run with `uv run python main.py <dir> ...`; tests with `uv run pytest` (unit tests need no model downloads).
- Must work on Windows, macOS and Linux: no shell-specific scripts (use Python in `scripts/`), use `pathlib`,
  and choose accelerators through `src/bib_recognition/device.py`, never by hardcoding CUDA.
- **Every PR that touches `main.py`, `src/` or `scripts/` must update `docs/ARCHITECTURE.md`** (Mermaid data-flow
  diagram, module graph, and module table). CI enforces this.
- Private test photos live in `tests/test_images/` (git-ignored) and are evaluated with `scripts/evaluate.py`. Never
  commit, upload, or open/view those images or the generated `eval_output/` reports; validate harness changes
  with synthetic images (e.g. `skimage.data`) instead.
- Memory: results and records must never hold decoded images; keep one image alive at a time and store
  embeddings as float32. Never hardcode a GPU size: VRAM limits go through `device.plan_vram_budget`.
- `.bibcache/` (per-folder detection cache) must never be committed. Bump `cache.CACHE_VERSION` or add the
  setting to `processor.cache_digest` whenever detection output changes.
- `src/bib_recognition/models/osnet.py` is vendored from torchreid (MIT). Keep its attribute names unchanged so the
  official checkpoints still load.
