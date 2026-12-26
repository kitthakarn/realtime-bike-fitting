import math

import numpy as np

from bikefit.angles import JOINTS
from bikefit.engine import Measurer


class FakeDetector:
    """เข่าแกว่ง 70-150 องศา รอบละ 30 เฟรม ข้อศอกคงที่ 160 องศา"""

    def __init__(self):
        self.n = 0

    def detect(self, frame, side, timestamp_ms=None):
        knee = math.radians(110 + 40 * math.sin(2 * math.pi * self.n / 30))
        self.n += 1
        elbow = math.radians(160)
        points = {"hip": (100, 0), "knee": (0, 0), "ankle": (100 * math.cos(knee), 100 * math.sin(knee)),
                  "elbow": (0, -100), "shoulder": (100, -100), "wrist": (100 * math.cos(elbow), -100 + 100 * math.sin(elbow))}
        return points, {j: 0.9 for j in JOINTS}


class Nobody:
    def detect(self, frame, side, timestamp_ms=None):
        return {}, {}


def run(detector, frames=180, **kwargs):
    measurer = Measurer(detector, "yolo26n-pose.pt", "left", **kwargs)
    frame = np.zeros((10, 10, 3), np.uint8)
    for i in range(frames):
        result = measurer.process(frame, i * 33)
    return measurer, result


def test_summary_counts_cycles_and_applies_knee_offset():
    measurer, result = run(FakeDetector())
    summary = measurer.summary()
    assert summary["cycles"] >= 4
    assert abs(summary["knee_extension"] - (150 - 13.1)) < 2
    assert abs(summary["elbow"] - 160) < 0.5
    assert summary["valid"] == 1.0 and summary["confidence"] == 0.9
    assert result["offset"] == 13.1


def test_explicit_offset_wins():
    measurer, result = run(FakeDetector(), knee_offset=0.0)
    assert abs(measurer.summary()["knee_extension"] - 150) < 2 and result["offset"] == 0.0


def test_no_person_gives_empty_summary():
    measurer, result = run(Nobody(), frames=10)
    summary = measurer.summary()
    assert summary["cycles"] == 0 and summary["knee_extension"] is None and summary["elbow"] is None
    assert summary["valid"] == 0.0 and result["shown"]["knee"] is None
