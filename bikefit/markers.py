"""ใช้สติกเกอร์สีที่ติดบนข้อต่อแทนจุดของโมเดล โมเดลบอกว่าควรมองหาตรงไหน สติกเกอร์บอกตำแหน่งจริง"""
import math
from collections import deque
from statistics import median

import cv2

# ช่วง HSV แบบ OpenCV (H 0-179) ทดสอบกับคลิปจริงเฉพาะสีฟ้า
COLORS = {
    "blue": ((90, 120, 120), (115, 255, 255)),
    "green": ((40, 100, 100), (80, 255, 255)),
    "pink": ((145, 100, 120), (172, 255, 255)),
}
# ทุกค่าเป็นสัดส่วนของความยาวลำตัว (ไหล่-สะโพก)
SEARCH = 0.25  # ระยะค้นหารอบตำแหน่งที่คาดไว้
MIN_SIDE, MAX_SIDE = 0.05, 0.25  # ขนาดสติกเกอร์ที่ยอมรับ
HISTORY = 15
CONFIRM = 5  # ต้องเจอติดกันกี่เฟรมจึงเชื่อว่าข้อต่อนั้นมีสติกเกอร์ กันสีฟ้าอื่นที่แวบเข้ามา


class MarkerTracker:
    def __init__(self, color):
        self.low, self.high = COLORS[color]
        self.offsets = {}  # ข้อต่อ -> ระยะจากจุดของโมเดลไปสติกเกอร์ในเฟรมที่เจอล่าสุด
        self.streak = {}

    def _blobs(self, frame, torso):
        mask = cv2.inRange(cv2.cvtColor(frame, cv2.COLOR_BGR2HSV), self.low, self.high)
        _, _, stats, centres = cv2.connectedComponentsWithStats(mask)
        shortest, longest = MIN_SIDE * torso, MAX_SIDE * torso
        return [(float(x), float(y)) for (_, _, w, h, area), (x, y) in zip(stats[1:], centres[1:])
                if shortest <= w <= longest and shortest <= h <= longest and area >= 0.4 * w * h]

    def has_sticker(self, joint):
        """ยืนยันแล้วว่าข้อต่อนี้มีสติกเกอร์"""
        return self.streak.get(joint, 0) >= CONFIRM

    def apply(self, frame, points, confidence):
        """คืน (points, confidence, ชื่อข้อต่อที่เจอสติกเกอร์ในเฟรมนี้)
        ไม่เจอแต่เคยเจอ: ใช้ระยะเดิมจากจุดของโมเดล เส้นจะได้ไม่กระโดดตอนสติกเกอร์ถูกบัง"""
        if not points:
            return points, confidence, set()
        torso = math.dist(points["shoulder"], points["hip"])
        blobs = self._blobs(frame, torso)
        expected = {}
        for joint, (x, y) in points.items():
            history = self.offsets.get(joint) if self.streak.get(joint, 0) >= CONFIRM else None
            dx, dy = (median(o[0] for o in history), median(o[1] for o in history)) if history else (0, 0)
            expected[joint] = (x + dx, y + dy)
        # จับคู่จากระยะใกล้สุดก่อน สติกเกอร์หนึ่งอันใช้กับข้อต่อเดียว
        pairs = sorted((math.dist(expected[j], blob), j, i) for j in points for i, blob in enumerate(blobs))
        matched, used = {}, set()
        for distance, joint, i in pairs:
            if distance <= SEARCH * torso and joint not in matched and i not in used:
                matched[joint] = blobs[i]
                used.add(i)
        result, scores = dict(expected), dict(confidence)
        for joint in points:
            # ยืนยันแล้วคงไว้ตลอด ยังไม่ยืนยันแล้วขาดช่วงให้เริ่มนับใหม่
            if joint in matched:
                self.streak[joint] = self.streak.get(joint, 0) + 1
            elif self.streak.get(joint, 0) < CONFIRM:
                self.streak[joint] = 0
                self.offsets.pop(joint, None)
        confirmed = {j: blob for j, blob in matched.items() if self.streak[j] >= CONFIRM}
        for joint, (x, y) in matched.items():
            self.offsets.setdefault(joint, deque(maxlen=HISTORY)).append(
                (x - points[joint][0], y - points[joint][1]))
        for joint, blob in confirmed.items():
            result[joint], scores[joint] = blob, 1.0
        return result, scores, set(confirmed)
