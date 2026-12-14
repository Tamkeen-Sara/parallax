"""ONNX models ask for CUDA and the CPU, never TensorRT (the Kaggle image of December 2026 lists
TensorRT without its libraries, and a session that asked for it ran on the CPU alone)."""

from __future__ import annotations

import onnxruntime as ort

from parallax.core.onnx import onnx_providers


def test_tensorrt_is_left_out_and_cuda_comes_first(monkeypatch):
    monkeypatch.setattr(ort, "get_available_providers",
                        lambda: ["TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"])
    assert onnx_providers() == ["CUDAExecutionProvider", "CPUExecutionProvider"]


def test_a_cpu_only_machine_gets_the_cpu(monkeypatch):
    monkeypatch.setattr(ort, "get_available_providers", lambda: ["CPUExecutionProvider"])
    assert onnx_providers() == ["CPUExecutionProvider"]


def test_no_model_asks_onnxruntime_for_every_provider():
    from pathlib import Path

    root = Path(__file__).resolve().parents[1] / "parallax"
    offenders = [str(p) for p in root.rglob("*.py") if "providers=ort.get_available_providers()" in p.read_text(encoding="utf-8")]
    assert offenders == []
