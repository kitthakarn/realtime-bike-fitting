import pytest

from bikefit import ergonomics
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
