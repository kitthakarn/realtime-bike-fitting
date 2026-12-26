from bikefit.angles import JOINTS
from bikefit.smoothing import PointSmoother


def run(xs, confidence=1.0):
    smoother = PointSmoother()
    out = []
    for i, x in enumerate(xs):
        out.append(smoother.push(i, {j: (x, 0.0) for j in JOINTS}, {j: confidence for j in JOINTS}))
    return out


def test_output_frame_lags_three_frames_and_never_steps_back():
    assert [frame for frame, _, _ in run(range(10))] == [0, 0, 0, 0, 1, 2, 3, 4, 5, 6]


def test_steady_motion_is_not_distorted():
    frame, points, _ = run([2 * i for i in range(12)])[-1]
    assert all(abs(points[j][0] - 2 * frame) < 1e-9 for j in JOINTS)


def test_single_spike_is_removed_from_shoulder_and_reduced_on_knee():
    xs = [100.0] * 7
    xs[3] = 130.0
    _, points, _ = run(xs)[-1]
    assert points["shoulder"][0] == 100.0
    assert 100.0 < points["knee"][0] < 130.0


def test_low_confidence_points_are_left_raw():
    xs = [100.0] * 7
    xs[3] = 130.0
    _, points, _ = run(xs, confidence=0.2)[-1]
    assert points["shoulder"][0] == 130.0
