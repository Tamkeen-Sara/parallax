"""Tiled detection: small people at the back are found, duplicates merge, close people stay apart."""

import cv2
import numpy as np

from parallax.perception.detectors import Detections, Detector, SlicedDetector, fuse_split_boxes, merge_boxes, tile_boxes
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


def test_merge_drops_a_cut_fragment_even_when_it_scores_higher_than_the_whole_box():
    # The fragment of a small, far person is often more confident than the whole-frame box of the
    # same person, so a score-ordered merge alone keeps both; the covering check must not depend on
    # which one was scored, or ran, first.
    boxes = np.array([[100, 100, 200, 300], [100, 100, 200, 190]], np.float32)  # second is the first, cut in half
    keep = merge_boxes(boxes, np.array([0.6, 0.95], np.float32), ["person"] * 2, [False, True])
    assert keep == [0]


def test_fuse_split_boxes_unions_a_person_split_by_a_tile_row():
    # Head and torso in the top tile, legs in the bottom tile, overlapping by less than the 0.5 IoU
    # that ordinary NMS needs to treat two boxes as duplicates of each other.
    boxes = np.array([[300, 400, 400, 600], [300, 480, 400, 650]], np.float32)
    scores = np.array([0.8, 0.7], np.float32)
    ix = max(0.0, min(boxes[0, 2], boxes[1, 2]) - max(boxes[0, 0], boxes[1, 0]))
    iy = max(0.0, min(boxes[0, 3], boxes[1, 3]) - max(boxes[0, 1], boxes[1, 1]))
    union = 200 * 100 + 170 * 100 - ix * iy
    assert (ix * iy) / union < 0.5, "the two fragments must not already look like IoU duplicates"
    fused_boxes, fused_scores, fused_labels, fused_cut = fuse_split_boxes(boxes, scores, ["person", "person"], [True, True])
    assert len(fused_boxes) == 1
    assert fused_boxes[0].tolist() == [300, 400, 400, 650], "the union covers head to feet, not just one tile's share"
    assert fused_scores[0] == 0.8
    assert fused_cut == [True]


def test_sliced_detector_reports_one_box_for_a_person_split_across_a_tile_row():
    # 136 px tall: too short to pass the whole-frame pass's own 40 px threshold (136 * 560 / 1920 =
    # 39.7), so only the tile crops see this person at all, and they see them cut in half at the row
    # border of a 2x2 grid with 0.2 overlap. Without fuse_split_boxes this is two boxes, not one.
    split_person = (900, 472, 1000, 608)
    frame = _frame([split_person])
    base = BrightBlobDetector()
    assert len(base.detect(frame)) == 0, "the whole frame must not see this person at all"
    found = SlicedDetector(base, rows=2, cols=2, overlap=0.2).detect(frame)
    assert len(found) == 1, "one person must give one box, not a separate head/torso and legs box"
    b = found.xyxy[0]
    assert b[1] <= 472 + 5 and b[3] >= 608 - 5, "the kept box still spans the full person, head to feet"


def test_tiles_find_a_small_back_row_person_that_the_whole_frame_misses():
    back_row = (1500, 120, 1550, 200)  # 80 px tall: 23 px after downscaling the whole frame, 42 px in a crop
    front = (300, 400, 520, 1000)
    frame = _frame([back_row, front])
    base = BrightBlobDetector()
    assert len(base.detect(frame)) == 1, "the whole frame sees only the front person"
    found = SlicedDetector(base, rows=2, cols=2, overlap=0.2).detect(frame)
    xs = sorted(int(b[0]) for b in found.xyxy)
    assert len(found) == 2 and abs(xs[0] - 300) <= 3 and abs(xs[1] - 1500) <= 3, "the crops find the back row person, and the front person is not counted twice"
