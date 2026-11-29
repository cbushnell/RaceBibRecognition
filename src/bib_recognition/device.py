"""
Cross-platform accelerator selection and GPU memory budgeting for torch and onnxruntime.

Nothing here assumes a particular GPU size: the VRAM budget is either given explicitly
(--max-vram-gb) or derived from the free memory reported by the device at start-up.
"""

from dataclasses import dataclass
from functools import lru_cache

GB = 1024 ** 3
DEFAULT_MARGIN = 0.10      # keep 10% of free VRAM unclaimed
DEFAULT_ONNX_SHARE = 0.25  # InsightFace (onnxruntime) share; the rest goes to torch models


@lru_cache(maxsize=1)
def torch_device():
    """Best available torch device: cuda -> mps -> cpu."""
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def cuda_available():
    import torch

    return torch.cuda.is_available()


def gpu_memory_info():
    """(free_bytes, total_bytes) on the current CUDA device, or None without CUDA."""
    import torch

    if not torch.cuda.is_available():
        return None
    return torch.cuda.mem_get_info()


@dataclass(frozen=True)
class VramBudget:
    total_bytes: int      # budget for this process
    device_bytes: int     # physical device size
    onnx_bytes: int
    torch_bytes: int
    source: str           # 'explicit' | 'auto'

    def describe(self):
        return (f"{self.total_bytes / GB:.1f} GB ({self.source}; device {self.device_bytes / GB:.1f} GB) "
                f"-> onnxruntime {self.onnx_bytes / GB:.1f} GB, torch {self.torch_bytes / GB:.1f} GB")


def plan_vram_budget(max_vram_gb=None, free_bytes=None, total_bytes=None,
                     margin=DEFAULT_MARGIN, onnx_share=DEFAULT_ONNX_SHARE):
    """
    Split a VRAM budget between onnxruntime and torch.

    Args:
        max_vram_gb: explicit budget in GB, or None for auto (free * (1 - margin))
        free_bytes / total_bytes: device memory; queried from torch when omitted

    Returns:
        VramBudget, or None when no CUDA device is available
    """
    if free_bytes is None or total_bytes is None:
        info = gpu_memory_info()
        if info is None:
            return None
        free_bytes, total_bytes = info

    if max_vram_gb is not None:
        budget = int(max_vram_gb * GB)
        source = "explicit"
        if budget > free_bytes:
            print(f"Warning: --max-vram-gb {max_vram_gb} exceeds free VRAM "
                  f"({free_bytes / GB:.1f} GB); using it anyway")
    else:
        budget = int(free_bytes * (1 - margin))
        source = "auto"

    budget = max(0, min(budget, total_bytes))
    onnx = int(budget * onnx_share)
    return VramBudget(total_bytes=budget, device_bytes=total_bytes,
                      onnx_bytes=onnx, torch_bytes=budget - onnx, source=source)


def apply_torch_budget(budget):
    """Cap torch's caching allocator to its share of the budget."""
    if budget is None:
        return
    import torch

    fraction = min(1.0, budget.torch_bytes / budget.device_bytes)
    torch.cuda.set_per_process_memory_fraction(fraction)


@lru_cache(maxsize=1)
def _available_onnx_providers():
    import onnxruntime as ort

    return tuple(ort.get_available_providers())


def onnx_providers(available=None):
    """onnxruntime execution provider names available here, in preference order."""
    available = set(available if available is not None else _available_onnx_providers())
    preferred = ["CUDAExecutionProvider", "CoreMLExecutionProvider", "CPUExecutionProvider"]
    return [p for p in preferred if p in available] or ["CPUExecutionProvider"]


def onnx_session_config(budget=None, available=None):
    """
    Keyword arguments for onnxruntime sessions (passed through FaceAnalysis).

    - CUDA: gpu_mem_limit from the budget and arena_extend_strategy=kSameAsRequested, so the
      arena grows only as needed instead of doubling.
    - CPU-only: disable the CPU memory arena so freed memory is returned between images.

    Returns:
        dict with 'providers', 'provider_options' and optionally 'sess_options'
    """
    providers = onnx_providers(available)
    options = []
    for p in providers:
        if p == "CUDAExecutionProvider":
            opts = {"arena_extend_strategy": "kSameAsRequested"}
            if budget is not None:
                opts["gpu_mem_limit"] = str(budget.onnx_bytes)
            options.append(opts)
        else:
            options.append({})

    config = {"providers": providers, "provider_options": options}
    if providers[0] == "CPUExecutionProvider":
        import onnxruntime as ort

        so = ort.SessionOptions()
        so.enable_cpu_mem_arena = False
        config["sess_options"] = so
    return config


def onnx_ctx_id(available=None):
    """InsightFace ctx_id: 0 when a GPU provider is in use, -1 for CPU only."""
    return 0 if onnx_providers(available)[0] != "CPUExecutionProvider" else -1


def is_out_of_memory(exc):
    """True for torch CUDA OOM and onnxruntime allocation failures."""
    try:
        import torch

        if isinstance(exc, torch.cuda.OutOfMemoryError):
            return True
    except (ImportError, AttributeError):
        pass
    text = str(exc).lower()
    return any(s in text for s in ("out of memory", "failed to allocate memory", "cudnn_status_alloc_failed",
                                   "bfcarena", "cuda error 2"))
