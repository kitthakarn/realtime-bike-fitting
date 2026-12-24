import math

import pytest

from bikefit.filters import HALF, LiveFilter, fill_gaps, smooth


def test_fill_only_short_interior_gaps():
    assert fill_gaps([0, None, None, 3]) == [0, 1, 2, 3]
    long_gap = [0] + [None] * 6 + [7]
    assert fill_gaps(long_gap) == long_gap
    assert fill_gaps([None, 1, None]) == [None, 1, None]


def test_smooth_keeps_pedal_cycle_peaks():
    # 80 รอบ/นาที ที่ 30 FPS แอมพลิจูด 40 องศา
    signal = [110 + 40 * math.sin(2 * math.pi * (80 / 60) * i / 30) for i in range(150)]
    assert max(abs(a - b) for a, b in zip(signal, smooth(signal))) < 0.5


def test_live_filter_matches_offline_with_delay():
    signal = [float((i * 7) % 11) for i in range(30)]
    live = LiveFilter()
    shown = [live.push(v) for v in signal]
    offline = smooth(signal)
    for i in range(10, 30):
        assert shown[i] == pytest.approx(offline[i - HALF])


def test_live_filter_warmup_never_steps_back_in_time():
    # สัญญาณเพิ่มอย่างเดียว ค่าที่แสดงต้องไม่ย้อนกลับ มิฉะนั้นจะเกิดรอบปั่นปลอมตอนเริ่มวัด
    live = LiveFilter()
    shown = [live.push(float(10 * i)) for i in range(20)]
    assert shown == sorted(shown)
    assert shown[HALF:] == pytest.approx([10.0 * i for i in range(20 - HALF)])
