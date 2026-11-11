"""Tiled detection: small people at the back are found, duplicates merge, close people stay apart."""

import cv2
import numpy as np

from parallax.perception.detectors import Detections, Detector, SlicedDetector, merge_boxes, tile_boxes
from parallax.perception.video import Frame


class BrightBlobDetector(Detector):
    """A stand-in detector for the test only: bright blobs are people, and a blob counts only if it is
    at least 40 px tall once the image is scaled to 560 px, which is how a downscaling detector loses small people."""

    name = "blobs"

    def detect(self, frame: Frame) -> Detections:
        h, w = frame.image.shape[:2]
        gray = cv2.cvtColor(frame.image, cv2.COLOR_BGR2GRAY)
        contours, _ = cv2.findContours((gray > 200).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        found = []
        for c in contours:
            x, y, bw, bh = cv2.boundingRect(c)
            if bh * 560 / max(h, w) >= 40:
                found.append([x, y, x + bw, y + bh])
        return Detections(np.asarray(found, np.float32).reshape(-1, 4), np.full(len(found), 0.9, np.float32), ["person"] * len(found))


def _frame(people):
    img = np.zeros((1080, 1920, 3), np.uint8)
    for x1, y1, x2, y2 in people:
        img[y1:y2, x1:x2] = 255
    return Frame("cam", 0, 0.0, img, 1.0)


def test_tiles_cover_the_frame_and_overlap():
    tiles = tile_boxes(1920, 1080, 2, 2, 0.2)
    assert len(tiles) == 4
    assert min(t[0] for t in tiles) == 0 and max(t[2] for t in tiles) == 1920
    assert min(t[1] for t in tiles) == 0 and max(t[3] for t in tiles) == 1080
    assert tiles[0][2] > tiles[1][0], "neighbouring tiles share a strip"


def test_merge_removes_duplicates_and_keeps_two_close_people():
    boxes = np.array([[100, 100, 200, 300], [102, 101, 201, 301], [210, 100, 310, 300]], np.float32)
    keep = merge_boxes(boxes, np.array([0.9, 0.8, 0.85], np.float32), ["person"] * 3, [False] * 3)
    assert keep == [0, 2], "the duplicate goes, the neighbour sitting close stays"


def test_merge_drops_a_box_cut_by_a_tile_edge_when_a_whole_box_covers_it():
    boxes = np.array([[100, 100, 200, 300], [100, 100, 200, 190]], np.float32)  # the second is the same person cut in half
    keep = merge_boxes(boxes, np.array([0.9, 0.7], np.float32), ["person"] * 2, [False, True])
    assert keep == [0]


def test_tiles_find_a_small_back_row_person_that_the_whole_frame_misses():
    back_row = (1500, 120, 1550, 200)  # 80 px tall: 23 px after downscaling the whole frame, 42 px in a crop
    front = (300, 400, 520, 1000)
    frame = _frame([back_row, front])
    base = BrightBlobDetector()
    assert len(base.detect(frame)) == 1, "the whole frame sees only the front person"
    found = SlicedDetector(base, rows=2, cols=2, overlap=0.2).detect(frame)
    xs = sorted(int(b[0]) for b in found.xyxy)
    assert len(found) == 2 and abs(xs[0] - 300) <= 3 and abs(xs[1] - 1500) <= 3, "the crops find the back row person, and the front person is not counted twice"
