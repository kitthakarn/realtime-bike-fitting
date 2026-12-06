import pytest

from bikefit.angles import angle_deg
from bikefit.overlay import arc_span


@pytest.mark.parametrize("a, c", [((1, 0), (0, 1)), ((0, 1), (1, 0)), ((-1, 0), (0, -1)),
                                  ((1, 0), (-1, 0.01)), ((-1, 0.01), (1, 0)), ((3, 4), (-2, 1))])
def test_arc_sweep_equals_interior_angle(a, c):
    start, end = arc_span((0, 0), a, c)
    assert end - start == pytest.approx(angle_deg(a, (0, 0), c))


def test_arc_covers_the_bisector_side():
    # แขนสองข้างอยู่ที่ +x และ +y (ภาพ y ชี้ลง) ส่วนโค้งต้องอยู่ช่วง 0-90
    assert arc_span((0, 0), (1, 0), (0, 1)) == pytest.approx((0, 90))
    assert arc_span((0, 0), (0, 1), (1, 0)) == pytest.approx((0, 90))
