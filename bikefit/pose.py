"""ครอบ MediaPipe Pose Landmarker ให้คืนข้อต่อด้านเดียวเป็นพิกัดพิกเซล"""
from pathlib import Path

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision

DEFAULT_MODEL = Path(__file__).resolve().parent.parent / "models" / "pose_landmarker_full.task"

# หมายเลขจุดของ MediaPipe Pose (33 จุด)
LANDMARKS = {
    "left": {"shoulder": 11, "elbow": 13, "wrist": 15, "hip": 23, "knee": 25, "ankle": 27},
    "right": {"shoulder": 12, "elbow": 14, "wrist": 16, "hip": 24, "knee": 26, "ankle": 28},
}


class PoseDetector:
    def __init__(self, model_path=DEFAULT_MODEL, video=True):
        model_path = Path(model_path)
        if not model_path.is_file():
            raise FileNotFoundError(f"ไม่พบไฟล์โมเดล {model_path} (ดูวิธีดาวน์โหลดใน README.md)")
        self.video = video
        options = vision.PoseLandmarkerOptions(
            # ส่งเป็น bytes เพื่อเลี่ยงปัญหาพาธที่มีอักษรไทยบน Windows
            base_options=mp_tasks.BaseOptions(model_asset_buffer=model_path.read_bytes()),
            running_mode=vision.RunningMode.VIDEO if video else vision.RunningMode.IMAGE,
            num_poses=1,
        )
        self.landmarker = vision.PoseLandmarker.create_from_options(options)

    def detect(self, frame_bgr, side, timestamp_ms=None):
        """คืน (points, confidence) หรือ ({}, {}) ถ้าไม่พบคน"""
        height, width = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        if self.video:
            result = self.landmarker.detect_for_video(image, int(timestamp_ms))
        else:
            result = self.landmarker.detect(image)
        if not result.pose_landmarks:
            return {}, {}
        landmarks = result.pose_landmarks[0]
        points, confidence = {}, {}
        for joint, index in LANDMARKS[side].items():
            lm = landmarks[index]
            points[joint] = (lm.x * width, lm.y * height)
            confidence[joint] = lm.visibility
        return points, confidence

    def close(self):
        self.landmarker.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
