# RaceBibRecognition

- Run with `uv run python main.py <dir> ...`; tests with `uv run pytest` (unit tests need no model downloads).
- Must work on Windows, macOS and Linux: no shell-specific scripts (use Python in `scripts/`), use `pathlib`,
  and choose accelerators through `src/bib_recognition/device.py`, never by hardcoding CUDA.
- **Every PR that touches `main.py`, `src/` or `scripts/` must update `docs/ARCHITECTURE.md`** (Mermaid data-flow
  diagram, module graph, and module table). CI enforces this.
- `src/bib_recognition/models/osnet.py` is vendored from torchreid (MIT). Keep its attribute names unchanged so the
  official checkpoints still load.
