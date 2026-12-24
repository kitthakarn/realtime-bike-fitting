"""เติมช่วงที่ขาดและลดสัญญาณรบกวนของมุม (ค่าเริ่มต้นตามเอกสารโครงงาน)"""
from collections import deque

MAX_GAP = 5
# Savitzky-Golay กำลังสอง หน้าต่าง 7 เฟรม: รักษายอดสัญญาณได้ดีกว่า moving average
COEFFS = (-2, 3, 6, 7, 6, 3, -2)
HALF = len(COEFFS) // 2


def fill_gaps(values, max_gap=MAX_GAP):
    """ประมาณเชิงเส้นเฉพาะช่วง None ที่ยาวไม่เกิน max_gap และมีค่าขนาบทั้งสองข้าง"""
    result = list(values)
    last = None
    for i, value in enumerate(result):
        if value is None:
            continue
        if last is not None and 0 < i - last - 1 <= max_gap:
            step = (value - result[last]) / (i - last)
            for k in range(last + 1, i):
                result[k] = result[last] + step * (k - last)
        last = i
    return result


def _smooth_window(window):
    return sum(c * v for c, v in zip(COEFFS, window)) / sum(COEFFS)


def smooth(values):
    """ใช้กับข้อมูลที่บันทึกแล้ว ตำแหน่งที่หน้าต่างไม่ครบจะคงค่าเดิม"""
    filled = fill_gaps(values)
    result = list(filled)
    for i in range(HALF, len(filled) - HALF):
        window = filled[i - HALF:i + HALF + 1]
        if None not in window:
            result[i] = _smooth_window(window)
    return result


class LiveFilter:
    """ใช้ตอนวัดสด ค่าที่คืนช้ากว่าภาพปัจจุบัน HALF เฟรม (ราว 100 ms ที่ 30 FPS)"""

    def __init__(self):
        self.buffer = deque(maxlen=len(COEFFS))

    def push(self, value):
        self.buffer.append(value)
        if len(self.buffer) < len(COEFFS):
            # ช่วงเริ่มต้นแสดงค่าดิบที่หน่วงเท่ากับตอนปกติ เวลาจะได้ไม่ย้อนกลับเมื่อหน้าต่างเต็ม
            return self.buffer[max(len(self.buffer) - 1 - HALF, 0)]
        window = fill_gaps(self.buffer)
        return window[HALF] if None in window else _smooth_window(window)
