"""ONNX export with a parity check against torch. Needs torch, onnx and onnxruntime.

The exported graph has one input named ``images`` of shape ``[batch, 3, H, W]`` and one output
named ``embeddings`` of shape ``[batch, D]``, with a dynamic batch axis. This is what the
runtime adapter for ``reid/appearance`` expects (docs/CONTRACTS.md, section 2).
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Sequence

import numpy as np
import torch


def export_onnx(
    model: torch.nn.Module,
    path: str | Path,
    input_size: Sequence[int],
    opset: int = 17,
    input_name: str = "images",
    output_name: str = "embeddings",
) -> Path:
    """Export an image embedding model. The model is moved to CPU float32 and put in eval mode."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    model = model.cpu().float().eval()
    dummy = torch.randn(2, 3, int(input_size[0]), int(input_size[1]))
    kwargs = dict(
        input_names=[input_name],
        output_names=[output_name],
        dynamic_axes={input_name: {0: "batch"}, output_name: {0: "batch"}},
        opset_version=opset,
        do_constant_folding=True,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            # torch 2.9 and later default to the dynamo exporter, which needs onnxscript.
            # The TorchScript exporter is enough for these models and works on every torch 2.x.
            torch.onnx.export(model, dummy, str(path), dynamo=False, **kwargs)
        except TypeError:
            torch.onnx.export(model, dummy, str(path), **kwargs)
    import onnx

    onnx.checker.check_model(str(path))
    return path


def onnx_parity(
    model: torch.nn.Module,
    onnx_path: str | Path,
    input_size: Sequence[int],
    batch_sizes: Sequence[int] = (1, 3),
    seed: int = 0,
    real_batch: np.ndarray | None = None,
) -> dict:
    """Compare onnxruntime against torch on random and, if given, real inputs.

    Using two batch sizes also proves that the batch axis is really dynamic.
    """
    import onnxruntime as ort

    model = model.cpu().float().eval()
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    inp, outp = sess.get_inputs()[0], sess.get_outputs()[0]
    g = torch.Generator().manual_seed(seed)
    batches = [torch.randn(b, 3, int(input_size[0]), int(input_size[1]), generator=g) for b in batch_sizes]
    if real_batch is not None and len(real_batch):
        batches.append(torch.from_numpy(np.asarray(real_batch, dtype=np.float32)))
    max_diff = 0.0
    min_cos = 1.0
    shapes = []
    for x in batches:
        with torch.no_grad():
            ref = model(x).numpy()
        got = sess.run([outp.name], {inp.name: x.numpy()})[0]
        if got.shape != ref.shape:
            raise RuntimeError(f"ONNX output shape {got.shape} differs from torch {ref.shape}")
        shapes.append(list(got.shape))
        max_diff = max(max_diff, float(np.abs(got - ref).max()))
        cos = (got * ref).sum(1) / (np.linalg.norm(got, axis=1) * np.linalg.norm(ref, axis=1) + 1e-12)
        min_cos = min(min_cos, float(cos.min()))
    return {
        "max_abs_diff": max_diff,
        "min_cosine": min_cos,
        "input_name": inp.name,
        "output_name": outp.name,
        "checked_shapes": shapes,
        "onnxruntime": ort.__version__,
    }
