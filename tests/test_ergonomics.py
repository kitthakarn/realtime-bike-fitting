import pytest

from bikefit import ergonomics
from bikefit.angles import torso_angle
from bikefit.overlay import GREEN, RED, YELLOW, arc_colors


@pytest.mark.parametrize("name, value, expected", [
    ("knee", 148, "ok"), ("knee", 140, "ok"), ("knee", 155, "ok"),
    ("knee", 136, "near"), ("knee", 160, "near"),
    ("knee", 134.9, "out"), ("knee", 170, "out"),
    ("elbow", 155, "ok"), ("elbow", 165, "ok"), ("elbow", 146, "near"), ("elbow", 169, "near"),
    ("elbow", 120, "out"), ("elbow", 171, "out"),
    ("shoulder", 80, None), ("knee", None, None),
])
def test_status(name, value, expected):
    assert ergonomics.status(name, value) == expected


def test_saddle_hint_direction():
    assert ergonomics.saddle_hint(148) is None
    assert ergonomics.saddle_hint(130) == "saddle low?"
    assert ergonomics.saddle_hint(165) == "saddle high?"


class FakeCycle:
    def __init__(self, extension):
        self.extension = extension


class FakeTracker:
    def __init__(self, extensions):
        self.cycles = [FakeCycle(e) for e in extensions]


def test_arc_colors_follow_status():
    shown = {"knee": 90.0, "elbow": 155.0, "shoulder": 80.0}
    assert arc_colors(shown) == {"elbow": GREEN}  # ยังไม่มีรอบปั่น เข่าไม่ถูกระบายสี
    colors = arc_colors({**shown, "elbow": 120.0}, FakeTracker([148, 158]))
    assert colors == {"elbow": RED, "knee": YELLOW}  # ใช้รอบล่าสุด และไหล่ไม่มีสี


@pytest.mark.parametrize("name, value, comfort, medium", [
    ("knee", 142, "ok", "near"),
    ("knee", 138, "near", "out"),
    ("elbow", 169, "near", "out"),
    ("torso", 40, None, "ok"),
    ("torso", 47, None, "near"),
    ("torso", 55, None, "out"),
])
def test_medium_mode_is_stricter(name, value, comfort, medium):
    assert ergonomics.status(name, value) == comfort
    assert ergonomics.status(name, value, "medium") == medium


def test_saddle_hint_uses_mode_range():
    assert ergonomics.saddle_hint(142) is None
    assert ergonomics.saddle_hint(142, "medium") == "saddle low?"


@pytest.mark.parametrize("shoulder, expected", [((100, 0), 45), ((-100, 0), 45), ((100, 100), 0), ((0, 0), 90)])
def test_torso_angle_from_horizontal_either_direction(shoulder, expected):
    points = {"hip": (0, 100), "shoulder": shoulder}
    assert torso_angle(points, {"hip": 1, "shoulder": 1}) == pytest.approx(expected)


def test_torso_angle_needs_confident_points():
    assert torso_angle({"hip": (0, 1), "shoulder": (1, 0)}, {"hip": 1, "shoulder": 0.2}) is None
    assert torso_angle({}, {}) is None


@pytest.mark.parametrize("name, value, expected", [
    ("torso", 18, "ok"), ("torso", 32, "near"), ("torso", 40, "out"),
    ("shoulder", 88, "ok"), ("shoulder", 110, "out"),
    ("elbow", 90, None), ("knee", 150, "ok"),
])
def test_aero_mode(name, value, expected):
    assert ergonomics.status(name, value, "aero") == expected


def test_shoulder_is_coloured_only_in_aero_mode():
    shown = {"elbow": 90.0, "shoulder": 88.0}
    assert arc_colors(shown, mode="aero") == {"shoulder": GREEN}
    assert "shoulder" not in arc_colors(shown, mode="medium")


@pytest.mark.parametrize("name, value, expected", [
    ("knee", 145, "ok"), ("knee", 153, "near"), ("knee", 130, "out"),
    ("elbow", 150, None), ("torso", 40, None), ("shoulder", 90, None),
])
def test_mtb_judges_knee_only(name, value, expected):
    assert ergonomics.status(name, value, "mtb") == expected


def test_modes_offered():
    assert list(ergonomics.RANGES) == ["comfort", "medium", "aero", "mtb"]
