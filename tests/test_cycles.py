import math

import pytest

from bikefit.cycles import CycleTracker


def pedal(frames, rpm=80, fps=30, phase=0.0):
    """มุมเข่าจำลอง แกว่ง 70-150 องศา"""
    return [110 + 40 * math.sin(2 * math.pi * rpm / 60 * i / fps + phase) for i in range(frames)]


def run(values):
    tracker = CycleTracker()
    for v in values:
        tracker.push(v)
    return tracker


@pytest.mark.parametrize("phase", [0.0, math.pi / 2, math.pi, 3 * math.pi / 2])
def test_values_per_cycle_from_any_start(phase):
    tracker = run(pedal(300, phase=phase))  # 10 วินาที = 13.3 รอบ
    assert 11 <= len(tracker.cycles) <= 13
    for c in tracker.cycles:
        assert c.extension == pytest.approx(150, abs=1)
        assert c.flexion == pytest.approx(70, abs=1)


def test_noise_does_not_create_extra_cycles():
    noisy = [v + (3 if i % 2 else -3) for i, v in enumerate(pedal(300))]
    assert 11 <= len(run(noisy).cycles) <= 13


def test_still_leg_gives_no_cycle():
    tracker = run([140 + (i % 5) for i in range(200)])
    assert tracker.cycles == [] and tracker.average() is None


def test_long_gap_discards_partial_cycle():
    values = pedal(150)
    values[60:80] = [None] * 20
    for c in run(values).cycles:
        assert c.extension == pytest.approx(150, abs=1)
        assert c.flexion == pytest.approx(70, abs=1)


def test_short_gap_is_tolerated():
    values = pedal(150)
    values[50:53] = [None] * 3
    assert len(run(values).cycles) == len(run(pedal(150)).cycles)
