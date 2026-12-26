"""ลดการกระตุกของเส้น Skeleton บนจอ (มุมใน CSV และการประเมินไม่ผ่านตัวกรองนี้)"""
from collections import deque

from bikefit.angles import MIN_CONFIDENCE
from bikefit.filters import COEFFS, HALF

# จุดที่แทบไม่ขยับตอนปั่น กรองแรงกว่าได้ ส่วนเข่ากับข้อเท้าเคลื่อนเร็ว ใช้ Savitzky-Golay รักษายอด
STEADY = ("shoulder", "elbow", "wrist", "hip")


def _trimmed_mean(values):
    kept = sorted(values)[1:-1]
    return sum(kept) / len(kept)


def _savgol(values):
    return sum(c * v for c, v in zip(COEFFS, values)) / sum(COEFFS)


class PointSmoother:
    """คืนภาพกับจุดข้อต่อของเฟรมที่ช้ากว่าล่าสุด HALF เฟรม (เฟรมเดียวกับค่ามุมจาก LiveFilter)
    จุดจึงนิ่งขึ้นโดยเส้นไม่ลากตามหลังภาพ"""

    def __init__(self):
        self.buffer = deque(maxlen=len(COEFFS))

    def push(self, frame, points, confidence):
        self.buffer.append((frame, points, confidence))
        full = len(self.buffer) == len(COEFFS)
        frame, points, confidence = self.buffer[HALF if full else max(len(self.buffer) - 1 - HALF, 0)]
        if not full:
            return frame, points, confidence
        smoothed = dict(points)
        for joint in points:
            # ต้องเชื่อถือได้ครบทั้งหน้าต่าง ไม่เช่นนั้นใช้จุดดิบ กันจุดเดาลากเส้นเพี้ยน
            if any(joint not in p or c[joint] < MIN_CONFIDENCE for _, p, c in self.buffer):
                continue
            reduce = _trimmed_mean if joint in STEADY else _savgol
            smoothed[joint] = tuple(reduce([p[joint][axis] for _, p, _ in self.buffer]) for axis in (0, 1))
        return frame, smoothed, confidence
