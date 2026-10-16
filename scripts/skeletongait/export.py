"""Export a pretrained SkeletonGait checkpoint from OpenGait as a ``reid/gait`` bundle.

SkeletonGait (Fan et al., AAAI 2024) is DeepGaitV2 run on skeleton maps rendered from COCO-17
keypoints. OpenGait publishes checkpoints on Hugging Face (``opengait/OpenGait``) for GREW,
Gait3D, CCPG, OU-MVLP and SUSTech1K. This script:

1. downloads the checkpoint and reads the matching OpenGait config,
2. rebuilds the network from OpenGait's own building blocks and loads the weights strictly,
   so any mismatch with the published architecture is an error,
3. exports the inference path (backbone, temporal max pooling, horizontal pyramid, separate
   FCs) to ONNX with dynamic batch and time axes,
4. checks ONNX against torch on random and on real skeleton maps at two sequence lengths,
5. writes the bundle with ``preprocess.py`` (the skeleton map rendering) beside the weights.

OpenGait's code and checkpoints are for academic use only, so the bundle's licence says so and
the platform must not ship it in a product. The OpenGait source must be cloned first:

    git clone --depth 1 https://github.com/ShiqiYu/OpenGait.git runs/vendor/OpenGait
    python scripts/skeletongait/export.py --dataset GREW
    parallax bundle import runs/bundles/skeletongait_grew.zip

The embedding is the 16 part features of 256 values each, flattened to 4096 and L2-normalised by
the runtime; OpenGait compares them with Euclidean distance, which on normalised vectors ranks
pairs the same way as cosine similarity.
"""

from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import sys
import types
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CHECKPOINTS = {
    "GREW": "GREW/DeepGaitV2/SkeletonGait/checkpoints/SkeletonGait-180000.pt",
    "Gait3D": "Gait3D/DeepGaitV2/SkeletonGait/checkpoints/SkeletonGait-60000.pt",
    "CCPG": "CCPG/DeepGaitV2/SkeletonGait/checkpoints/SkeletonGait-60000.pt",
    "OUMVLP": "OUMVLP/DeepGaitV2/SkeletonGait/checkpoints/SkeletonGait-120000.pt",
}
SEQ_LEN = 30


def _opengait_modules(opengait: Path):
    """OpenGait's network blocks, without importing its training stack."""
    import torch.nn as nn

    def clones(module, n):
        return nn.ModuleList([copy.deepcopy(module) for _ in range(n)])

    stub = types.ModuleType("utils")
    stub.clones = clones
    stub.is_list_or_tuple = lambda x: isinstance(x, (list, tuple))
    sys.modules["utils"] = stub
    spec = importlib.util.spec_from_file_location("opengait_modules", opengait / "opengait" / "modeling" / "modules.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def build_network(model_cfg: dict, m):
    """DeepGaitV2 as OpenGait builds it (``deepgaitv2.py``), with an inference-only forward."""
    import torch
    import torch.nn as nn

    blocks = {"2d": m.BasicBlock2D, "p3d": m.BasicBlockP3D, "3d": m.BasicBlock3D}
    mode = model_cfg["Backbone"]["mode"]
    in_channels = model_cfg["Backbone"]["in_channels"]
    layers = model_cfg["Backbone"]["layers"]
    channels = model_cfg["Backbone"]["channels"]
    strides = [[1, 1], [1, 2, 2], [1, 2, 2], [1, 1, 1]] if mode == "3d" else [[1, 1], [2, 2], [2, 2], [1, 1]]

    class SkeletonGait(nn.Module):
        def __init__(self):
            super().__init__()
            self.inplanes = channels[0]
            self.layer0 = m.SetBlockWrapper(nn.Sequential(m.conv3x3(in_channels, self.inplanes, 1), nn.BatchNorm2d(self.inplanes), nn.ReLU(inplace=True)))
            self.layer1 = m.SetBlockWrapper(self._make(m.BasicBlock2D, channels[0], strides[0], layers[0], mode))
            self.layer2 = self._make(blocks[mode], channels[1], strides[1], layers[1], mode)
            self.layer3 = self._make(blocks[mode], channels[2], strides[2], layers[2], mode)
            self.layer4 = self._make(blocks[mode], channels[3], strides[3], layers[3], mode)
            if mode == "2d":
                self.layer2, self.layer3, self.layer4 = (m.SetBlockWrapper(x) for x in (self.layer2, self.layer3, self.layer4))
            self.FCs = m.SeparateFCs(16, channels[3], channels[2])
            self.BNNecks = m.SeparateBNNecks(16, channels[2], class_num=model_cfg["SeparateBNNecks"]["class_num"])
            self.HPP = m.HorizontalPoolingPyramid(bin_num=[16])

        def _make(self, block, planes, stride, blocks_num, mode):
            if max(stride) > 1 or self.inplanes != planes * block.expansion:
                if mode == "3d":
                    down = nn.Sequential(nn.Conv3d(self.inplanes, planes * block.expansion, kernel_size=[1, 1, 1], stride=stride, padding=[0, 0, 0], bias=False), nn.BatchNorm3d(planes * block.expansion))
                elif mode == "2d":
                    down = nn.Sequential(m.conv1x1(self.inplanes, planes * block.expansion, stride=stride), nn.BatchNorm2d(planes * block.expansion))
                else:
                    down = nn.Sequential(nn.Conv3d(self.inplanes, planes * block.expansion, kernel_size=[1, 1, 1], stride=[1, *stride], padding=[0, 0, 0], bias=False), nn.BatchNorm3d(planes * block.expansion))
            else:
                down = lambda x: x  # noqa: E731
            seq = [block(self.inplanes, planes, stride=stride, downsample=down)]
            self.inplanes = planes * block.expansion
            s = [1, 1] if mode in ("2d", "p3d") else [1, 1, 1]
            seq += [block(self.inplanes, planes, stride=s) for _ in range(1, blocks_num)]
            return nn.Sequential(*seq)

        def forward(self, maps):
            # maps: [n, s, 2, 64, 44] -> [n, 2, s, 64, 44], as DeepGaitV2.forward does for 5D input.
            x = maps.transpose(1, 2).contiguous()
            x = self.layer4(self.layer3(self.layer2(self.layer1(self.layer0(x)))))
            x = torch.max(x, dim=2)[0]  # temporal max pooling over the whole sequence
            feat = self.FCs(self.HPP(x))  # [n, 256, 16]
            return feat.flatten(1)

    return SkeletonGait()


def main(argv: list[str] | None = None) -> int:
    import torch

    from huggingface_hub import hf_hub_download

    from parallax.core.bundle import export_bundle

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dataset", default="GREW", choices=sorted(CHECKPOINTS))
    ap.add_argument("--opengait", default=str(ROOT / "runs" / "vendor" / "OpenGait"))
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    opengait = Path(args.opengait)
    if not (opengait / "opengait" / "modeling" / "modules.py").exists():
        print(f"OpenGait source not found at {opengait}. Clone it first (see this script's docstring).", file=sys.stderr)
        return 2
    out = Path(args.out or ROOT / "runs" / "bundles" / f"skeletongait_{args.dataset.lower()}")
    work = out.parent / f"{out.name}_work"
    work.mkdir(parents=True, exist_ok=True)

    cfg_path = opengait / "configs" / "skeletongait" / f"skeletongait_{args.dataset}.yaml"
    model_cfg = yaml.safe_load(cfg_path.read_text())["model_cfg"]
    ckpt_path = hf_hub_download("opengait/OpenGait", CHECKPOINTS[args.dataset])
    state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state = state.get("model", state)

    net = build_network(model_cfg, _opengait_modules(opengait))
    net.load_state_dict(state, strict=True)
    net.eval()
    print(f"loaded {CHECKPOINTS[args.dataset]} strictly ({sum(p.numel() for p in net.parameters()) / 1e6:.1f} M parameters)")

    onnx_path = work / "skeletongait.onnx"
    dummy = torch.rand(1, SEQ_LEN, 2, 64, 44)
    torch.onnx.export(
        net, (dummy,), str(onnx_path), input_names=["maps"], output_names=["embedding"],
        dynamic_axes={"maps": {0: "batch", 1: "time"}, "embedding": {0: "batch"}}, opset_version=17, dynamo=False,
    )

    import onnxruntime as ort

    spec = importlib.util.spec_from_file_location("preprocess", HERE / "preprocess.py")
    pp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pp)
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(0)
    real = pp.prepare(_walking_sequence(rng, 40))
    worst = 0.0
    for x in (rng.random((2, 20, 2, 64, 44), np.float32), real[:, :SEQ_LEN], real):
        with torch.no_grad():
            ref = net(torch.from_numpy(np.ascontiguousarray(x))).numpy()
        got = sess.run(None, {"maps": np.ascontiguousarray(x, np.float32)})[0]
        worst = max(worst, float(np.abs(ref - got).max() / (np.abs(ref).max() + 1e-8)))
    print(f"ONNX parity: max relative difference {worst:.2e} over batch 2 x 20, 1 x {SEQ_LEN} and 1 x 40 frames")
    if worst > 1e-3:
        print("ONNX output differs from torch; the bundle is not written.", file=sys.stderr)
        return 3

    zip_path = export_bundle(
        out,
        module="reid",
        component="gait",
        name=f"skeletongait-{args.dataset.lower()}",
        files={"skeletongait.onnx": onnx_path, "preprocess.py": HERE / "preprocess.py"},
        framework="onnx",
        io={
            "input": "maps",
            "output": "embedding",
            "embedding_dim": 4096,
            "sequence_length": SEQ_LEN,
            "keypoint_format": "coco17",
            "preprocess": "preprocess.py",
            "input_layout": "[batch, time, 2 (limb map, joint map), 64, 44] from preprocess.prepare(keypoints [T, 17, 3] in pixels)",
        },
        metrics={"onnx_parity_max_rel_diff": worst},
        calibration={},
        training={"source": f"opengait/OpenGait {CHECKPOINTS[args.dataset]}", "config": f"configs/skeletongait/skeletongait_{args.dataset}.yaml", "trained_on": args.dataset, "fine_tuned": False},
        licence={"code": "OpenGait: academic use only, no commercial use", "weights": "OpenGait checkpoint: academic use only, no commercial use", "data": f"{args.dataset}: research use"},
        intended_use="Gait channel of Module 2 for the Parallax FYP research prototype. Academic use only; not for the product.",
        limitations=(
            f"Pretrained on {args.dataset} keypoints without fine-tuning on campus footage. Needs walking frames with reliable "
            "COCO-17 keypoints; keypoints from a different pose estimator than the one used for training shift the maps."
        ),
    )
    print(f"bundle: {zip_path}")
    return 0


def _walking_sequence(rng, frames: int) -> np.ndarray:
    base = np.array([[50, 10], [47, 8], [53, 8], [44, 9], [56, 9], [40, 25], [60, 25], [36, 40], [64, 40], [34, 55], [66, 55],
                     [44, 55], [56, 55], [43, 75], [57, 75], [42, 95], [58, 95]], np.float32) * 3 + [400, 120]
    seq = np.zeros((frames, 17, 3), np.float32)
    for t in range(frames):
        s = np.sin(2 * np.pi * t / 15)
        k = base.copy()
        k[[13, 15], 0] += 25 * s
        k[[14, 16], 0] -= 25 * s
        k[:, 0] += 4 * t
        seq[t, :, :2] = k + rng.normal(0, 1.5, k.shape)
        seq[t, :, 2] = 0.9
    return seq


if __name__ == "__main__":
    sys.exit(main())
