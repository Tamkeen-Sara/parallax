"""Training configuration, loaded from YAML.

One YAML file fully describes a training run. The same file drives a Kaggle run and a local
run, and its hash (``config_hash``) is written into the exported bundle under
``training.config_hash`` so that any bundle in the registry can be traced back to the exact
settings that produced it.

The hash covers everything that changes the trained model (data, backbone, optimiser,
schedule, seed). It deliberately ignores fields that only say where files go or how the run
is reported (``output_dir``, ``notebook``, ``kaggle``), so the same experiment run on Kaggle
and on the workstation gets the same hash.

This module imports neither torch nor numpy, so the live platform can read training configs
without the training extras installed.
"""

from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any, Literal, Optional

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator

from parallax.core.bundle import config_hash as _hash_dict

# Fields that do not influence the trained weights and are therefore left out of the hash.
_HASH_EXCLUDE = {"output_dir", "keep_intermediate", "notebook", "kaggle", "licence", "intended_use", "limitations", "version"}

DatasetFormat = Literal["market1501", "celebreid", "folder", "synthetic"]


class DatasetSpec(BaseModel):
    """One dataset on disk.

    ``format`` decides how the folder is read:

    * ``market1501``: ``bounding_box_train``, ``query``, ``bounding_box_test`` with file names
      ``<pid>_c<cam>s<seq>_<frame>_<n>.jpg``.
    * ``celebreid``: ``train``, ``query``, ``gallery`` with Market-style names.
    * ``folder``: one sub-folder per identity, optionally inside ``train``, ``query`` and
      ``gallery`` split folders. Used for CHIRLA crops.
    * ``synthetic``: generated on the fly in Market-1501 format (tests and smoke runs).

    ``use`` says whether the dataset feeds training, evaluation, or both. When ``root`` does not
    exist the runner searches ``/kaggle/input`` and ``./data`` for a matching folder, because
    Kaggle mount paths depend on the dataset slug.
    """

    name: str
    format: DatasetFormat = "market1501"
    root: str = ""
    use: Literal["train", "eval", "both"] = "both"
    synthetic: dict[str, Any] = Field(default_factory=dict, description="Arguments for synthetic.make_synthetic_market")


class KaggleSpec(BaseModel):
    """How to run this config as a Kaggle kernel. Only used by the Kaggle backend."""

    slug: str = ""
    title: str = ""
    dataset_sources: list[str] = Field(default_factory=list)
    competition_sources: list[str] = Field(default_factory=list)
    kernel_sources: list[str] = Field(default_factory=list)
    model_sources: list[str] = Field(default_factory=list)
    enable_gpu: bool = True
    enable_internet: bool = True
    machine_shape: Optional[str] = Field(default=None, description="For example NvidiaTeslaT4; only sent when set")
    repo_url: str = "https://github.com/Tamkeen-Sara/parallax"
    repo_ref: str = "main"
    code_dataset: str = Field(
        default="",
        description=(
            "Private Kaggle dataset (owner/name) that receives a wheel of the local code before each push and is "
            "attached to the kernel, so Kaggle runs exactly the workstation's code even when the repository is private"
        ),
    )


class CalibrationSpec(BaseModel):
    val_identity_fraction: float = Field(default=0.1, description="Share of training identities held out for calibration")
    min_val_identities: int = 4
    reject_rule: Literal["frr", "far"] = Field(
        default="frr",
        description="frr: tau_reject is where 1 percent of genuine pairs fall below it. far: where the false accept rate is target_rate.",
    )
    target_rate: float = 0.01
    margin_percentile: float = 25.0
    camera_norm_lambda: float = Field(default=0.4, description="Passed through to the runtime, not fitted here")
    max_impostor_pairs: int = 2_000_000


class TrainConfig(BaseModel):
    module: str = "reid"
    component: str = "appearance"
    name: str = "clip-reid-vitb16"
    version: Optional[str] = None

    datasets: list[DatasetSpec] = Field(default_factory=list)

    backbone: Literal["clip-vit-b16", "tiny-clip-test", "tiny-test"] = "clip-vit-b16"
    backbone_weights: Optional[str] = Field(
        default=None, description="open_clip pretrained tag (default 'openai') or a path to a local checkpoint file"
    )
    embedding_dim: int = 512
    input_size: list[int] = Field(default_factory=lambda: [256, 128], description="[H, W]")

    seed: int = 1
    epochs: int = 40
    warmup_epochs: int = 5
    warmup_factor: float = 0.1
    P: int = Field(default=16, description="Identities per batch")
    K: int = Field(default=4, description="Images per identity per batch")
    lr: float = Field(default=5e-6, description="Backbone learning rate (Adam)")
    head_lr_mult: float = Field(default=10.0, description="Learning rate multiplier for the BNNeck and classifier")
    weight_decay: float = 1e-4
    label_smoothing: float = 0.1
    triplet_margin: float = 0.3
    id_loss_weight: float = 1.0
    triplet_loss_weight: float = 1.0
    prompt_stage: bool = Field(
        default=False,
        description=(
            "Run CLIP-ReID stage one (learned text prompts per identity with both CLIP towers frozen) before training, "
            "then add stage two's image to text loss. Needs a CLIP backbone"
        ),
    )
    stage1_epochs: int = Field(default=120, description="Stage one epochs over the training images' cached features")
    stage1_lr: float = 3.5e-4
    stage1_warmup_epochs: int = 5
    stage1_batch_size: int = 64
    prompt_ctx_tokens: int = Field(default=4, description="Learned word vectors per identity in 'A photo of a X X X X person.'")
    i2t_loss_weight: float = Field(default=1.0, description="Weight of stage two's image to text cross entropy")
    amp: bool = Field(default=True, description="Mixed precision, only used when CUDA is available")
    num_workers: int = 2
    eval_batch_size: int = 128
    max_steps_per_epoch: Optional[int] = None
    eval_every: int = 0

    calibration: CalibrationSpec = Field(default_factory=CalibrationSpec)
    onnx_opset: int = 17
    onnx_parity_tolerance: float = 1e-3

    output_dir: str = ""
    keep_intermediate: bool = Field(
        default=False,
        description="Keep reid.onnx, the unzipped bundle folder and checkpoint.pt next to bundle.zip. "
        "Off by default so a Kaggle output download is only the bundle zip and the summary.",
    )
    notebook: str = ""
    smoke: bool = Field(default=False, description="Cap epochs, steps and evaluation size so a CPU run takes seconds")

    licence: dict[str, str] = Field(default_factory=dict)
    intended_use: str = ""
    limitations: str = ""
    kaggle: KaggleSpec = Field(default_factory=KaggleSpec)

    @field_validator("input_size")
    @classmethod
    def _two_dims(cls, v: list[int]) -> list[int]:
        if len(v) != 2 or min(v) <= 0:
            raise ValueError("input_size must be [H, W] with positive integers")
        return v

    @model_validator(mode="after")
    def _check(self) -> "TrainConfig":
        if self.P < 2 or self.K < 2:
            raise ValueError("P and K must both be at least 2, otherwise batch-hard triplet mining has no positives or negatives")
        if self.prompt_stage and self.backbone == "tiny-test":
            raise ValueError("prompt_stage needs a CLIP backbone (clip-vit-b16, or tiny-clip-test for tests)")
        return self

    # Derived values

    @property
    def config_hash(self) -> str:
        data = self.model_dump(mode="json", exclude=_HASH_EXCLUDE)
        # Smoke runs differ in effective settings, so the flag stays in the hash.
        return _hash_dict(data)

    def effective_epochs(self) -> int:
        return min(self.epochs, 10) if self.smoke else self.epochs

    def effective_stage1_epochs(self) -> int:
        return min(self.stage1_epochs, 3) if self.smoke else self.stage1_epochs

    def effective_steps_per_epoch(self, natural: int) -> int:
        cap = self.max_steps_per_epoch
        if self.smoke:
            cap = min(cap or 10, 10)
        return max(1, min(natural, cap) if cap else natural)

    def resolved_output_dir(self) -> Path:
        if self.output_dir:
            return Path(self.output_dir)
        if on_kaggle():
            return Path("/kaggle/working")
        return Path("runs/training") / f"{self.module}-{self.component}-{self.config_hash}"

    def train_datasets(self) -> list[DatasetSpec]:
        return [d for d in self.datasets if d.use in ("train", "both")]

    def eval_datasets(self) -> list[DatasetSpec]:
        return [d for d in self.datasets if d.use in ("eval", "both")]


def on_kaggle() -> bool:
    return bool(os.environ.get("KAGGLE_KERNEL_RUN_TYPE")) or Path("/kaggle/working").is_dir()


def _set_dotted(data: dict[str, Any], dotted: str, value: Any) -> None:
    """Set ``a.b.c`` in nested dicts. A numeric part indexes a list, as in ``datasets.0.root``."""
    node: Any = data
    parts = dotted.split(".")
    for p in parts[:-1]:
        if isinstance(node, list):
            node = node[int(p)]
        else:
            node = node.setdefault(p, {})
    if isinstance(node, list):
        node[int(parts[-1])] = value
    else:
        node[parts[-1]] = value


set_dotted = _set_dotted


def load_config_dict(data: dict[str, Any], overrides: Optional[dict[str, Any]] = None) -> TrainConfig:
    data = copy.deepcopy(dict(data or {}))
    for k, v in (overrides or {}).items():
        _set_dotted(data, k, v)
    return TrainConfig(**data)


def load_config_text(text: str, overrides: Optional[dict[str, Any]] = None) -> TrainConfig:
    """Parse a YAML string. Kaggle notebooks embed their config as text and call this."""
    return load_config_dict(yaml.safe_load(text) or {}, overrides)


def load_config(path: str | Path, overrides: Optional[dict[str, Any]] = None) -> TrainConfig:
    """Load a YAML config. ``overrides`` maps dotted keys to values, for example ``{"epochs": 1}``."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"training config not found: {p}")
    return load_config_text(p.read_text(), overrides)


def parse_override(text: str) -> tuple[str, Any]:
    """Turn ``key.sub=value`` from the command line into a dotted key and a YAML-typed value."""
    if "=" not in text:
        raise ValueError(f"override must look like key=value, got '{text}'")
    k, v = text.split("=", 1)
    return k.strip(), yaml.safe_load(v)
