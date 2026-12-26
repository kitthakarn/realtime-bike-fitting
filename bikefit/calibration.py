"""ค่าเอนเอียงมุมเข่าของแต่ละโมเดล (องศา) = ค่าที่โมเดลอ่าน - ค่าจากจุดที่คนกำกับ

ค่าเฉลี่ยจากภาพเสือหมอบ 312 เฟรมของ dataset Zenodo 20800829 ใช้หักออกจากค่าบนจอ
อ้างอิงคนกำกับ ยังไม่ได้สอบเทียบกับโกนิโอมิเตอร์ และใช้กับเสือหมอบเท่านั้น
"""
from pathlib import Path

KNEE_OFFSETS = {
    "yolo26n-pose": 13.1,
    "yolo26m-pose": 11.0,
    "pose_landmarker_full": 9.8,
    "pose_landmarker_heavy": 8.1,
}


def knee_offset(model_path):
    """โมเดลที่ไม่เคยประเมินจะไม่ถูกแก้ค่า"""
    return KNEE_OFFSETS.get(Path(model_path).stem, 0.0)


def screen_offset(model_path, knee_has_sticker):
    """ค่าแก้สอบเทียบจากจุดเข่าของโมเดล เมื่อใช้สติกเกอร์ที่เข่าแทนแล้วจึงไม่หัก"""
    return 0.0 if knee_has_sticker else knee_offset(model_path)
