"""
Cross-platform accelerator selection for torch and onnxruntime.
"""

from functools import lru_cache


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


@lru_cache(maxsize=1)
def onnx_providers():
    """onnxruntime execution providers available on this machine, in preference order."""
    import onnxruntime as ort

    available = set(ort.get_available_providers())
    preferred = ["CUDAExecutionProvider", "CoreMLExecutionProvider", "CPUExecutionProvider"]
    providers = [p for p in preferred if p in available]
    return providers or ["CPUExecutionProvider"]


def onnx_ctx_id():
    """InsightFace ctx_id: 0 when a GPU provider is in use, -1 for CPU only."""
    return 0 if onnx_providers()[0] != "CPUExecutionProvider" else -1
