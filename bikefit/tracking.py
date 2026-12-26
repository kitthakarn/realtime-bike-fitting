"""เลือกคนเดิมข้ามเฟรม กันเส้น Skeleton กระโดดไปหาคนอื่นในภาพ (เช่น ผู้ฟิตจักรยาน)"""
import math


def pick_person(boxes, previous=None):
    """boxes: [(cx, cy, w, h)] คืนลำดับของกรอบที่เลือก
    มีคนเดิม: เอากรอบที่อยู่ใกล้ที่สุดถ้ายังอยู่ในระยะครึ่งกรอบเดิม ไม่เช่นนั้นเอากรอบใหญ่สุด"""
    if previous is not None:
        nearest = min(range(len(boxes)), key=lambda i: math.dist(boxes[i][:2], previous[:2]))
        if math.dist(boxes[nearest][:2], previous[:2]) <= 0.5 * max(previous[2:]):
            return nearest
    return max(range(len(boxes)), key=lambda i: boxes[i][2] * boxes[i][3])
