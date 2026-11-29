import time
from types import SimpleNamespace

import pytest

from bib_recognition.device import GB, is_out_of_memory, onnx_session_config, plan_vram_budget
from bib_recognition.memory import MemoryMonitor, format_report


def test_monitor_records_stage_peaks_without_vram():
    values = iter(range(100, 10_000, 100))
    mon = MemoryMonitor(interval=0.001, rss_reader=lambda: next(values) * 2 ** 20, enable_nvml=False)
    with mon:
        with mon.stage("ocr"):
            time.sleep(0.01)
        with mon.stage("faces"):
            pass
    rep = mon.report()
    assert rep["vram_available"] is False and rep["peak_vram_mb"] is None
    assert rep["stages"]["ocr"]["peak_ram_mb"] > 0 and rep["stages"]["ocr"]["calls"] == 1
    assert rep["stages"]["ocr"]["max_ram_increase_mb"] > 0
    assert "Peak RAM" in format_report(rep)


def test_monitor_tracks_vram_when_available():
    mon = MemoryMonitor(rss_reader=lambda: 1, vram_reader=lambda: 3 * GB, enable_nvml=False)
    with mon.stage("ocr"):
        pass
    rep = mon.report()
    assert rep["peak_vram_mb"] == 3072.0 and rep["stages"]["ocr"]["peak_vram_mb"] == 3072.0


def test_auto_budget_uses_free_memory_minus_margin():
    b = plan_vram_budget(free_bytes=20 * GB, total_bytes=24 * GB)
    assert b.source == "auto"
    assert b.total_bytes == int(20 * GB * 0.9)
    assert b.onnx_bytes + b.torch_bytes == b.total_bytes
    assert b.onnx_bytes == int(b.total_bytes * 0.25)


def test_explicit_budget_and_cap_at_device_size():
    b = plan_vram_budget(max_vram_gb=6, free_bytes=20 * GB, total_bytes=24 * GB)
    assert (b.source, b.total_bytes) == ("explicit", 6 * GB)
    assert plan_vram_budget(max_vram_gb=100, free_bytes=20 * GB, total_bytes=24 * GB).total_bytes == 24 * GB


def test_onnx_cuda_options_carry_budget():
    budget = plan_vram_budget(max_vram_gb=8, free_bytes=20 * GB, total_bytes=24 * GB)
    cfg = onnx_session_config(budget, available=["CUDAExecutionProvider", "CPUExecutionProvider"])
    assert cfg["providers"] == ["CUDAExecutionProvider", "CPUExecutionProvider"]
    assert cfg["provider_options"][0] == {"arena_extend_strategy": "kSameAsRequested",
                                          "gpu_mem_limit": str(2 * GB)}
    assert "sess_options" not in cfg


def test_onnx_cpu_only_disables_arena():
    pytest.importorskip("onnxruntime")
    cfg = onnx_session_config(None, available=["CPUExecutionProvider"])
    assert cfg["sess_options"].enable_cpu_mem_arena is False


def test_out_of_memory_detection():
    assert is_out_of_memory(RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB"))
    assert is_out_of_memory(RuntimeError("[ONNXRuntimeError] : 6 : Failed to allocate memory for requested buffer"))
    assert not is_out_of_memory(ValueError("bad bib"))


def test_detect_retries_with_smaller_canvas_on_oom():
    """BibRecognitionProcessor.detect fallback, exercised without loading any model."""
    pytest.importorskip("torch")
    pytest.importorskip("easyocr")
    from bib_recognition.processor import BibRecognitionProcessor
    from bib_recognition.memory import NullMonitor

    calls = []

    def fake_detect_once(path, refine, canvas):
        calls.append(canvas)
        if canvas > 1280:
            raise RuntimeError("CUDA out of memory")
        return {"canvas": canvas}

    proc = BibRecognitionProcessor.__new__(BibRecognitionProcessor)
    proc.ocr = SimpleNamespace(canvas_size=2560)
    proc.use_reid = True
    proc.reid_embedder = SimpleNamespace(batch_size=32)
    proc.monitor = NullMonitor()
    from collections import Counter
    proc.stats = Counter()
    proc._detect_once = fake_detect_once

    assert proc.detect("x.jpg") == {"canvas": 1280}
    assert calls == [2560, 1280]
    assert proc.stats["oom_fallbacks"] == 1 and proc.reid_embedder.batch_size == 16

    calls.clear()
    proc._detect_once = lambda *a: (_ for _ in ()).throw(RuntimeError("CUDA out of memory"))
    with pytest.raises(RuntimeError):
        proc.detect("x.jpg")
