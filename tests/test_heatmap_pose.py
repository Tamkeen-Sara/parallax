"""The heatmap pose backend maps a heatmap peak back to the right image pixel.

Worked example used below: a box from (100, 200) to (196, 456) is 96 by 256 pixels. Widened by 1.25
it is 120 by 320, and extended to the model's 3:4 aspect it becomes 240 by 320 around its centre
(148, 328). The model sees it at 192 by 256 input pixels, so one image pixel is 0.8 input pixels, and
the centre lands on input pixel (96, 128), which is heatmap cell (24, 32) at a stride of 4.
"""

import numpy as np
import pytest

from parallax.perception.detectors import Detections
from parallax.perception.pose import HeatmapPoseEstimator, build_pose
from parallax.perception.video import Frame

BOX = [100.0, 200.0, 196.0, 456.0]


class FakeHeatmapModel(HeatmapPoseEstimator):
    def __init__(self, peak=(24, 32), right_neighbour=0.0):
        super().__init__(model="")
        self.peak, self.right = peak, right_neighbour
        self.seen = None

    def _run(self, batch):
        self.seen = batch
        hm = np.zeros((len(batch), 17, 64, 48), np.float32)
        x, y = self.peak
        hm[:, :, y, x] = 0.9
        hm[:, :, y, x + 1] = self.right
        return hm


def _frame():
    return Frame("cam01", 0, 0.0, np.zeros((600, 400, 3), np.uint8), 25.0)


def _persons():
    return Detections(np.array([BOX], np.float32), np.array([0.9], np.float32), [None])


def test_the_box_centre_comes_back_to_the_same_image_pixel_with_the_peak_as_confidence():
    model = FakeHeatmapModel()
    kps = model.estimate(_frame(), _persons())
    assert model.seen.shape == (1, 3, 256, 192)
    assert len(kps) == 1 and kps[0].shape == (17, 3)
    assert np.allclose(kps[0][:, 0], 148.0) and np.allclose(kps[0][:, 1], 328.0)
    assert np.allclose(kps[0][:, 2], 0.9)


def test_a_higher_neighbour_moves_the_joint_a_quarter_cell_towards_it():
    kps = FakeHeatmapModel(right_neighbour=0.5).estimate(_frame(), _persons())
    # A quarter of a heatmap cell is one input pixel, which is 1.25 image pixels.
    assert np.allclose(kps[0][:, 0], 149.25) and np.allclose(kps[0][:, 1], 328.0)


def test_no_people_means_no_model_call():
    model = FakeHeatmapModel()
    assert model.estimate(_frame(), Detections.empty()) == [] and model.seen is None


def test_the_backend_needs_a_model_path():
    with pytest.raises(ValueError, match="pose_model"):
        build_pose("heatmap_onnx", "cpu", None)
