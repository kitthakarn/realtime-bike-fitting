"""เลือกตัวตรวจจับข้อต่อจากนามสกุลไฟล์โมเดล: .pt = YOLO, อื่น ๆ = MediaPipe

import ไลบรารีเฉพาะตอนใช้ เพราะ MediaPipe อยู่ใน .venv ส่วน YOLO อยู่ใน .venv-yolo
"""
from pathlib import Path

DEFAULT_MODEL = Path(__file__).resolve().parent.parent / "models" / "pose_landmarker_full.task"


def create_detector(model_path, video):
    if Path(model_path).suffix == ".pt":
        from bikefit.pose_yolo import YoloPoseDetector
        return YoloPoseDetector(model_path, track=video)
    from bikefit.pose import PoseDetector
    return PoseDetector(model_path, video=video)
