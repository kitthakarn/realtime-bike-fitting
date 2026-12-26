from collections import deque

import numpy as np
import pytest

from bikefit.angles import angle_deg
from bikefit.overlay import SIDE_BAR, arc_span, live_view


@pytest.mark.parametrize("a, c", [((1, 0), (0, 1)), ((0, 1), (1, 0)), ((-1, 0), (0, -1)),
                                  ((1, 0), (-1, 0.01)), ((-1, 0.01), (1, 0)), ((3, 4), (-2, 1))])
def test_arc_sweep_equals_interior_angle(a, c):
    start, end = arc_span((0, 0), a, c)
    assert end - start == pytest.approx(angle_deg(a, (0, 0), c))


def test_arc_covers_the_bisector_side():
    # แขนสองข้างอยู่ที่ +x และ +y (ภาพ y ชี้ลง) ส่วนโค้งต้องอยู่ช่วง 0-90
    assert arc_span((0, 0), (1, 0), (0, 1)) == pytest.approx((0, 90))
    assert arc_span((0, 0), (0, 1), (1, 0)) == pytest.approx((0, 90))


def view_of(width, height):
    frame = np.full((height, width, 3), 200, np.uint8)
    return live_view(frame, {}, {}, {"knee": None, "elbow": None, "shoulder": None}, 30.0, deque(maxlen=150))


def test_portrait_frame_gets_side_bars_for_panels():
    view = view_of(1080, 1920)  # ย่อเหลือ 450x800
    assert view.shape[:2] == (800, 450 + 2 * SIDE_BAR)
    # กลางภาพยังเป็นภาพต้นฉบับ ไม่มีตัวหนังสือทับ (ยกเว้นคำเตือนเมื่อไม่พบคน)
    assert (view[300:, SIDE_BAR:SIDE_BAR + 450] == 200).all()


def test_wide_frame_is_not_padded():
    assert view_of(1920, 1080).shape[:2] == (720, 1280)
