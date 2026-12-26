import cv2
import numpy as np

from bikefit.angles import JOINTS
from bikefit.markers import MarkerTracker

# ลำตัว (ไหล่-สะโพก) ยาว 200 px
MODEL = {"shoulder": (400.0, 100.0), "elbow": (460.0, 190.0), "wrist": (540.0, 250.0),
         "hip": (240.0, 220.0), "knee": (380.0, 320.0), "ankle": (340.0, 450.0)}
BLUE = (235, 170, 40)  # BGR ฟ้าแบบสติกเกอร์


def picture(*centres, color=BLUE, size=20):
    frame = np.full((500, 640, 3), 230, np.uint8)
    for x, y in centres:
        cv2.rectangle(frame, (x - size // 2, y - size // 2), (x + size // 2, y + size // 2), color, -1)
    return frame


def confidence(value=0.9):
    return {j: value for j in JOINTS}


def near(a, b):
    return abs(a[0] - b[0]) <= 1.5 and abs(a[1] - b[1]) <= 1.5


def run(frame, model=MODEL, score=0.9, times=5, tracker=None):
    tracker = tracker or MarkerTracker("blue")
    for _ in range(times):
        result = tracker.apply(frame, model, confidence(score))
    return result


def test_point_snaps_to_nearby_sticker():
    points, scores, found = run(picture((390, 80)), score=0.2)
    assert near(points["shoulder"], (390, 80)) and scores["shoulder"] == 1.0
    assert found == {"shoulder"} and points["ankle"] == MODEL["ankle"]


def test_far_or_wrong_size_or_wrong_colour_is_ignored():
    for frame in (picture((400, 400)), picture((390, 80), size=120), picture((390, 80), color=(40, 40, 200))):
        points, _, found = run(frame)
        assert not found and points == MODEL


def test_hidden_sticker_keeps_last_offset():
    tracker = MarkerTracker("blue")
    run(picture((390, 80)), tracker=tracker)
    moved = {j: (x + 10, y) for j, (x, y) in MODEL.items()}
    points, scores, found = tracker.apply(picture(), moved, confidence(0.7))
    assert near(points["shoulder"], (400, 80)) and not found and scores["shoulder"] == 0.7


def test_one_sticker_is_used_by_one_joint_only():
    close = dict(MODEL, elbow=(420.0, 120.0))
    _, _, found = run(picture((405, 105)), close)
    assert found == {"shoulder"}


def test_brief_flash_of_colour_is_ignored():
    tracker = MarkerTracker("blue")
    points, _, found = run(picture((390, 80)), times=2, tracker=tracker)
    assert not found and points == MODEL
    points, _, _ = run(picture(), times=1, tracker=tracker)
    assert points == MODEL


def test_no_person_returns_nothing():
    assert MarkerTracker("blue").apply(picture((390, 80)), {}, {}) == ({}, {}, set())
