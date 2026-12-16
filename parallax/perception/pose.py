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
        if device == "cuda":
            from parallax.core.onnx import preload_cuda

            preload_cuda()  # rtmlib picks its own onnxruntime providers, so this must run first
        urls = {
            "rtmpose-m": "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/rtmpose-m_simcc-body7_pt-body7_420e-256x192-e48f03d0_20230504.zip",
        }
        self.model = RTMPose(onnx_model=urls.get(model, model), model_input_size=(192, 256), backend="onnxruntime", device=device)

    def estimate(self, frame: Frame, persons: Detections) -> list[Optional[np.ndarray]]:  # pragma: no cover
        if len(persons) == 0:
            return []
        kps, scores = self.model(frame.image, bboxes=persons.xyxy.tolist())
        return [np.concatenate([k, s[:, None]], axis=1).astype(np.float32) for k, s in zip(kps, scores)]


class HeatmapPoseEstimator(PoseEstimator):
    """Any top-down heatmap pose model exported to ONNX, such as HRNet (the estimator behind the GREW
    keypoints SkeletonGait was trained on). Used to compare pose estimators on the same boxes; the
    live pipeline runs RTMPose.

    The model takes ``[N, 3, H, W]`` RGB crops normalised with the ImageNet mean and deviation and
    returns ``[N, 17, H / 4, W / 4]`` heatmaps. Each box is widened by ``padding`` and extended to the
    model's aspect ratio around its centre, as MMPose does for top-down models. A joint is the
    heatmap's peak, moved a quarter of a heatmap pixel towards the higher neighbour, and its
    confidence is the peak value.
    """

    name = "heatmap_onnx"
    MEAN = np.array([123.675, 116.28, 103.53], np.float32)
    STD = np.array([58.395, 57.12, 57.375], np.float32)

    def __init__(self, model: str, device: str = "cuda", input_size: tuple[int, int] = (192, 256), padding: float = 1.25):
        self.input_w, self.input_h = input_size
        self.padding = padding
        self.session = None
        if model:  # pragma: no cover - needs a model file
            import onnxruntime as ort

            from parallax.core.onnx import preload_cuda

            if device == "cuda":
                preload_cuda()
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if device == "cuda" else ["CPUExecutionProvider"]
            self.session = ort.InferenceSession(model, providers=providers)
            self.input_name = self.session.get_inputs()[0].name

    def _run(self, batch: np.ndarray) -> np.ndarray:  # pragma: no cover - needs a model file
        return self.session.run(None, {self.input_name: batch})[0]

    def _crop_box(self, box) -> tuple[float, float, float]:
        """Left, top and scale (input pixels per image pixel) of the model's view of one box."""
        x1, y1, x2, y2 = (float(v) for v in box)
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        w, h = (x2 - x1) * self.padding, (y2 - y1) * self.padding
        aspect = self.input_w / self.input_h
        if w > h * aspect:
            h = w / aspect
        else:
            w = h * aspect
        w = max(w, 1.0)
        return cx - w / 2, cy - (w / aspect) / 2, self.input_w / w

    def decode(self, heatmaps: np.ndarray, views: list[tuple[float, float, float]]) -> list[np.ndarray]:
        """Keypoints ``[17, 3]`` in image pixels from heatmaps ``[N, 17, h, w]``."""
        out = []
        for hm, (left, top, scale) in zip(heatmaps, views):
            k, hh, ww = hm.shape
            flat = hm.reshape(k, -1)
            idx = flat.argmax(axis=1)
            conf = flat.max(axis=1)
            ys, xs = (idx // ww).astype(np.float32), (idx % ww).astype(np.float32)
            for j in range(k):
                x, y = int(xs[j]), int(ys[j])
                if 0 < x < ww - 1:
                    xs[j] += 0.25 * np.sign(hm[j, y, x + 1] - hm[j, y, x - 1])
                if 0 < y < hh - 1:
                    ys[j] += 0.25 * np.sign(hm[j, y + 1, x] - hm[j, y - 1, x])
            stride_x, stride_y = self.input_w / ww, self.input_h / hh
            px = left + xs * stride_x / scale
            py = top + ys * stride_y / scale
            out.append(np.stack([px, py, conf], axis=1).astype(np.float32))
        return out

    def estimate(self, frame: Frame, persons: Detections) -> list[Optional[np.ndarray]]:
        import cv2

        if len(persons) == 0:
            return []
        views = [self._crop_box(b) for b in persons.xyxy]
        rgb = frame.image[:, :, ::-1]
        crops = []
        for left, top, scale in views:
            m = np.array([[scale, 0, -left * scale], [0, scale, -top * scale]], np.float32)
            c = cv2.warpAffine(rgb, m, (self.input_w, self.input_h), flags=cv2.INTER_LINEAR)
            crops.append(((c.astype(np.float32) - self.MEAN) / self.STD).transpose(2, 0, 1))
        heatmaps = self._run(np.ascontiguousarray(np.stack(crops), np.float32))
        return self.decode(np.asarray(heatmaps, np.float32), views)


def build_pose(name: str, device: str = "cuda", model: Optional[str] = None) -> PoseEstimator:
    if name == "rtmpose":
        return RTMPoseEstimator(device=device)
    if name == "heatmap_onnx":
        if not model:
            raise ValueError("pose heatmap_onnx needs perception.pose_model, the path of the ONNX model")
        return HeatmapPoseEstimator(model, device)
    if name == "sidecar":
        return SidecarPose()
    return PoseEstimator()
