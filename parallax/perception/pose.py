"""Pose estimation backends (COCO-17 keypoints)."""

from __future__ import annotations

from typing import Optional

import numpy as np

from parallax.perception.detectors import Detections
from parallax.perception.tracking import nearest_gt
from parallax.perception.video import Frame


class PoseEstimator:
    name = "none"

    def estimate(self, frame: Frame, persons: Detections) -> list[Optional[np.ndarray]]:
        return [None] * len(persons)


class SidecarPose(PoseEstimator):
    """Keypoints from the detection itself or from the matching ground-truth entry."""

    name = "sidecar"

    def estimate(self, frame: Frame, persons: Detections) -> list[Optional[np.ndarray]]:
        out: list[Optional[np.ndarray]] = []
        gt = frame.sidecar.get("persons") if frame.sidecar else None
        for i in range(len(persons)):
            if persons.keypoints is not None and persons.keypoints[i] is not None:
                out.append(persons.keypoints[i])
                continue
            g = nearest_gt(persons.xyxy[i], gt)
            out.append(np.array(g["kps"], np.float32) if g and g.get("kps") else None)
        return out


class RTMPoseEstimator(PoseEstimator):
    """RTMPose through ``rtmlib`` (Apache-2.0), ONNX Runtime backend."""

    name = "rtmpose"

    def __init__(self, model: str = "rtmpose-m", device: str = "cuda"):
        try:
            from rtmlib import RTMPose
        except ImportError as e:  # pragma: no cover
            raise RuntimeError("rtmlib is not installed. Run: pip install 'parallax[perception]'") from e
        urls = {
            "rtmpose-m": "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/rtmpose-m_simcc-body7_pt-body7_420e-256x192-e48f03d0_20230504.zip",
        }
        self.model = RTMPose(onnx_model=urls.get(model, model), model_input_size=(192, 256), backend="onnxruntime", device=device)

    def estimate(self, frame: Frame, persons: Detections) -> list[Optional[np.ndarray]]:  # pragma: no cover
        if len(persons) == 0:
            return []
        kps, scores = self.model(frame.image, bboxes=persons.xyxy.tolist())
        return [np.concatenate([k, s[:, None]], axis=1).astype(np.float32) for k, s in zip(kps, scores)]


def build_pose(name: str, device: str = "cuda") -> PoseEstimator:
    if name == "rtmpose":
        return RTMPoseEstimator(device=device)
    if name == "sidecar":
        return SidecarPose()
    return PoseEstimator()
