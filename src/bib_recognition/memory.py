"""
Host RAM and GPU VRAM measurement.

MemoryMonitor samples in a background thread and attributes peaks to named stages:

    monitor = MemoryMonitor()
    with monitor.stage("ocr"):
        ...
    monitor.report()

- RAM: process RSS via psutil.
- VRAM (CUDA only): device-wide usage via NVML (includes onnxruntime's arena, which torch
  cannot see), plus torch's own allocated/reserved peaks.
Missing backends degrade gracefully (RAM-only on macOS / without NVML).
"""

import ctypes
import gc
import sys
import threading
import time
from contextlib import contextmanager

MB = 2 ** 20


def _rss_reader():
    try:
        import psutil
    except ImportError:
        return None
    proc = psutil.Process()
    return lambda: proc.memory_info().rss


def _nvml_reader(device_index=0):
    try:
        import pynvml
        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(device_index)
        pynvml.nvmlDeviceGetMemoryInfo(handle)
    except Exception:
        return None
    return lambda: pynvml.nvmlDeviceGetMemoryInfo(handle).used


def _torch_cuda():
    try:
        import torch
        return torch if torch.cuda.is_available() else None
    except ImportError:
        return None


def release_host_memory():
    """Collect garbage and, on glibc, hand freed heap pages back to the OS."""
    gc.collect()
    if sys.platform.startswith("linux"):
        try:
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except Exception:
            pass


def release_gpu_memory():
    torch = _torch_cuda()
    if torch is not None:
        torch.cuda.empty_cache()


class MemoryMonitor:
    def __init__(self, interval=0.05, rss_reader=None, vram_reader=None, enable_nvml=True):
        self.interval = interval
        self._rss = rss_reader if rss_reader is not None else _rss_reader()
        self._vram = vram_reader if vram_reader is not None else (_nvml_reader() if enable_nvml else None)
        self._torch = _torch_cuda()
        self._lock = threading.Lock()
        self._active = []  # stack of stage names currently open
        self.stages = {}   # name -> stats
        self.peak_ram = 0
        self.peak_vram = 0
        self._stop = threading.Event()
        self._thread = None
        self.counters = {}

    @property
    def has_ram(self):
        return self._rss is not None

    @property
    def has_vram(self):
        return self._vram is not None

    # ------------------------------------------------------------------ sampling

    def sample(self):
        ram = self._rss() if self._rss else 0
        vram = self._vram() if self._vram else 0
        with self._lock:
            self.peak_ram = max(self.peak_ram, ram)
            self.peak_vram = max(self.peak_vram, vram)
            for name in self._active:
                st = self.stages[name]
                st["peak_ram"] = max(st["peak_ram"], ram)
                st["peak_vram"] = max(st["peak_vram"], vram)
        return ram, vram

    def _run(self):
        while not self._stop.wait(self.interval):
            self.sample()

    def start(self):
        if self._thread is None and (self._rss or self._vram):
            self._stop.clear()
            self._thread = threading.Thread(target=self._run, name="memory-monitor", daemon=True)
            self._thread.start()
        return self

    def stop(self):
        if self._thread is not None:
            self._stop.set()
            self._thread.join()
            self._thread = None
        self.sample()

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.stop()

    # ------------------------------------------------------------------ stages

    @contextmanager
    def stage(self, name):
        ram, vram = self.sample()
        with self._lock:
            st = self.stages.setdefault(name, {"calls": 0, "seconds": 0.0, "peak_ram": 0, "peak_vram": 0,
                                               "max_ram_increase": 0, "max_vram_increase": 0,
                                               "torch_peak_allocated": 0, "torch_peak_reserved": 0})
            st["calls"] += 1
            self._active.append(name)
        if self._torch is not None:
            self._torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        try:
            yield
        finally:
            end_ram, end_vram = self.sample()
            with self._lock:
                self._active.remove(name)
                st["seconds"] += time.perf_counter() - t0
                st["max_ram_increase"] = max(st["max_ram_increase"], st["peak_ram"] - ram)
                st["max_vram_increase"] = max(st["max_vram_increase"], st["peak_vram"] - vram)
                if self._torch is not None:
                    st["torch_peak_allocated"] = max(st["torch_peak_allocated"],
                                                     self._torch.cuda.max_memory_allocated())
                    st["torch_peak_reserved"] = max(st["torch_peak_reserved"],
                                                    self._torch.cuda.max_memory_reserved())

    def count(self, key, n=1):
        with self._lock:
            self.counters[key] = self.counters.get(key, 0) + n

    # ------------------------------------------------------------------ output

    def report(self):
        def mb(v):
            return round(v / MB, 1)

        with self._lock:
            return {
                "ram_available": self.has_ram,
                "vram_available": self.has_vram,
                "peak_ram_mb": mb(self.peak_ram),
                "peak_vram_mb": mb(self.peak_vram) if self.has_vram else None,
                "counters": dict(self.counters),
                "stages": {
                    name: {
                        "calls": st["calls"],
                        "seconds": round(st["seconds"], 2),
                        "peak_ram_mb": mb(st["peak_ram"]),
                        "max_ram_increase_mb": mb(st["max_ram_increase"]),
                        "peak_vram_mb": mb(st["peak_vram"]) if self.has_vram else None,
                        "max_vram_increase_mb": mb(st["max_vram_increase"]) if self.has_vram else None,
                        "torch_peak_allocated_mb": mb(st["torch_peak_allocated"]) if self._torch else None,
                        "torch_peak_reserved_mb": mb(st["torch_peak_reserved"]) if self._torch else None,
                    }
                    for name, st in self.stages.items()
                },
            }


def format_report(report, budget=None):
    """Plain-text table for the CLI."""
    lines = []
    head = f"Peak RAM: {report['peak_ram_mb']:.0f} MB"
    if report["peak_vram_mb"] is not None:
        head += f"   Peak VRAM (device): {report['peak_vram_mb']:.0f} MB"
    lines.append(head)
    if budget:
        lines.append(f"VRAM budget: {budget}")
    if report["counters"]:
        lines.append("Counters: " + ", ".join(f"{k}={v}" for k, v in sorted(report["counters"].items())))
    cols = ["stage", "calls", "sec", "peak RAM", "+RAM"]
    vram = report["peak_vram_mb"] is not None
    if vram:
        cols += ["peak VRAM", "+VRAM", "torch alloc", "torch rsvd"]
    lines.append("  ".join(f"{c:>11}" for c in cols))
    for name, st in report["stages"].items():
        row = [name, st["calls"], st["seconds"], st["peak_ram_mb"], st["max_ram_increase_mb"]]
        if vram:
            row += [st["peak_vram_mb"], st["max_vram_increase_mb"],
                    st["torch_peak_allocated_mb"], st["torch_peak_reserved_mb"]]
        lines.append("  ".join(f"{('-' if v is None else v):>11}" for v in row))
    return "\n".join(lines)


class NullMonitor:
    """Drop-in no-op used when measurement is disabled."""

    has_ram = has_vram = False

    @contextmanager
    def stage(self, name):
        yield

    def count(self, key, n=1):
        pass

    def start(self):
        return self

    def stop(self):
        pass

    def report(self):
        return None
