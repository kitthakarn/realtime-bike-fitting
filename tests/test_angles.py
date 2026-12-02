from pathlib import Path

import pytest

from bikefit.angles import angle_deg, compute_angles
from bikefit.dataset import load_clips

DATA = Path(__file__).resolve().parent.parent / "data" / "datasets" / "zenodo-20800829"


@pytest.mark.parametrize("c, expected", [((1, 0), 90), ((0, -1), 180), ((0, 1), 0), ((1, 1), 45)])
def test_angle(c, expected):
    assert angle_deg((0, 1), (0, 0), c) == pytest.approx(expected)


def test_coincident_points_give_none():
    assert angle_deg((0, 0), (0, 0), (1, 1)) is None


def test_low_confidence_only_hides_affected_angles():
    points = {"shoulder": (0, 0), "elbow": (1, 0), "wrist": (2, 1),
              "hip": (-1, 1), "knee": (0, 2), "ankle": (-1, 3)}
    confidence = dict.fromkeys(points, 0.9) | {"wrist": 0.2}
    angles = compute_angles(points, confidence)
    assert angles["elbow"] is None
    assert angles["knee"] is not None and angles["shoulder"] is not None


def test_no_person_gives_all_none():
    assert set(compute_angles({}, {}).values()) == {None}


@pytest.mark.skipif(not (DATA / "annotations.xml").is_file(), reason="ไม่มี dataset ในเครื่อง")
def test_dataset_layout():
    clips = load_clips(DATA)
    assert len(clips) == 20
    assert [f["index"] for c in clips for f in c["frames"]] == list(range(480))
    assert sum(c["side"] == "left" for c in clips) == 10
