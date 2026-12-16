"""The execution providers every ONNX model in the platform runs with.

onnxruntime-gpu lists TensorRT among its available providers even where the TensorRT libraries are
missing, as on the Kaggle image of December 2026. A session asked for every available provider then
fails to load TensorRT and falls back to the CPU alone, skipping CUDA, so a GPU run quietly becomes
a CPU run. Models therefore ask for CUDA when it is available and the CPU otherwise, never TensorRT.

A workstation with only PyTorch's own CUDA 12 and cuDNN 9 libraries installed, and no separate
system CUDA toolkit, has the same silent-CPU problem for a different reason: onnxruntime-gpu needs
those libraries on its own and cannot find PyTorch's copies unless told to look
(``docs/WORKSTATION_SHIFT.md``, Troubleshooting). ``preload_cuda`` makes it look, once per process,
before anything asks onnxruntime what providers are available.
"""

from __future__ import annotations

PREFERRED = ("CUDAExecutionProvider", "CPUExecutionProvider")
_preloaded = False


def preload_cuda() -> None:
    """Load onnxruntime's CUDA and cuDNN libraries from the copies PyTorch already ships, so a
    machine with PyTorch but no separate CUDA toolkit still gets the CUDA execution provider.
    Idempotent, and harmless on a CPU-only machine: onnxruntime then just keeps the CPU provider."""
    global _preloaded
    if _preloaded:
        return
    _preloaded = True
    try:
        import torch  # noqa: F401  (ort.preload_dlls borrows torch's bundled CUDA and cuDNN DLLs)
        import onnxruntime as ort

        ort.preload_dlls()
    except Exception:
        pass


def onnx_providers() -> list[str]:
    """CUDA first when onnxruntime offers it, then the CPU."""
    preload_cuda()
    import onnxruntime as ort

    avail = ort.get_available_providers()
    return [p for p in PREFERRED if p in avail] or ["CPUExecutionProvider"]
