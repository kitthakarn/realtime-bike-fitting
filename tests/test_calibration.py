from bikefit.calibration import knee_offset, screen_offset


def test_offset_follows_model_file_name():
    assert knee_offset("models/yolo26n-pose.pt") == 13.1
    assert knee_offset("models/yolo26m-pose.pt") == 11.0
    assert knee_offset("C:/x/pose_landmarker_full.task") == 9.8


def test_unknown_model_is_not_corrected():
    assert knee_offset("models/other.pt") == 0.0


def test_offset_is_kept_until_a_knee_sticker_is_found():
    assert screen_offset("yolo26n-pose.pt", knee_has_sticker=False) == 13.1
    assert screen_offset("yolo26n-pose.pt", knee_has_sticker=True) == 0.0
