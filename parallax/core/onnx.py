"""The execution providers every ONNX model in the platform runs with.

onnxruntime-gpu lists TensorRT among its available providers even where the TensorRT libraries are
missing, as on the Kaggle image of December 2026. A session asked for every available provider then
fails to load TensorRT and falls back to the CPU alone, skipping CUDA, so a GPU run quietly becomes
a CPU run. Models therefore ask for CUDA when it is available and the CPU otherwise, never TensorRT.
"""

from __future__ import annotations

PREFERRED = ("CUDAExecutionProvider", "CPUExecutionProvider")


def onnx_providers() -> list[str]:
    """CUDA first when onnxruntime offers it, then the CPU."""
    import onnxruntime as ort

    avail = ort.get_available_providers()
    return [p for p in PREFERRED if p in avail] or ["CPUExecutionProvider"]
