"""ครอบ Ultralytics YOLO Pose ให้ใช้แทน PoseDetector ของ MediaPipe ได้

ใช้ใน .venv-yolo (Ultralytics เป็นสัญญาอนุญาต AGPL-3.0)
"""
import os
from pathlib import Path

MODELS = Path(__file__).resolve().parent.parent / "models"
# ต้องตั้งก่อน import: ไม่ส่งสถิติ ไม่ติดตั้งแพ็กเกจเอง และเก็บค่าตั้งไว้ในโปรเจ็ค
(MODELS / "ultralytics").mkdir(parents=True, exist_ok=True)
os.environ.setdefault("YOLO_CONFIG_DIR", str(MODELS / "ultralytics"))
os.environ.setdefault("YOLO_OFFLINE", "true")
os.environ.setdefault("YOLO_AUTOINSTALL", "false")

from ultralytics import YOLO, settings  # noqa: E402

from bikefit.tracking import pick_person  # noqa: E402

settings.update({"sync": False})

# หมายเลขจุดแบบ COCO (17 จุด)
KEYPOINTS = {
    "left": {"shoulder": 5, "elbow": 7, "wrist": 9, "hip": 11, "knee": 13, "ankle": 15},
    "right": {"shoulder": 6, "elbow": 8, "wrist": 10, "hip": 12, "knee": 14, "ankle": 16},
}


class YoloPoseDetector:
    def __init__(self, model_path, imgsz=640, track=False):
        self.imgsz = imgsz
        self.track = track  # วิดีโอ: ตามคนเดิมข้ามเฟรม
        self.previous = None
        if not Path(model_path).is_file():
            raise FileNotFoundError(f"ไม่พบไฟล์โมเดล {model_path}")
        self.model = YOLO(str(model_path))

    def detect(self, frame_bgr, side, timestamp_ms=None):
        """คืน (points, confidence) ของคนที่กรอบใหญ่ที่สุด (หรือคนเดิมเมื่อ track) หรือ ({}, {})"""
        result = self.model.predict(frame_bgr, imgsz=self.imgsz, device="cpu", verbose=False)[0]
        if result.keypoints is None or len(result.boxes) == 0:
            return {}, {}
        boxes = result.boxes.xywh.tolist()
        person = pick_person(boxes, self.previous)
        if self.track:
            self.previous = boxes[person]
        xy = result.keypoints.xy[person].tolist()
        scores = result.keypoints.conf[person].tolist()
        points = {joint: tuple(xy[i]) for joint, i in KEYPOINTS[side].items()}
        confidence = {joint: scores[i] for joint, i in KEYPOINTS[side].items()}
        return points, confidence

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        pass
