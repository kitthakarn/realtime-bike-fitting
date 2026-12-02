"""แบ่งรอบการปั่นจากสัญญาณมุมเข่า โดยจบรอบที่จุดเข่าเหยียดสุด"""
from dataclasses import dataclass

from bikefit.filters import MAX_GAP

# มุมต้องกลับทิศอย่างน้อยเท่านี้จึงนับว่าผ่านจุดสูงสุด/ต่ำสุด (ช่วงการเคลื่อนไหวของเข่าราว 70 องศา)
HYSTERESIS = 20.0


@dataclass
class Cycle:
    number: int
    extension: float  # มุมเข่ามากสุดของรอบ (เหยียดสุด)
    flexion: float    # มุมเข่าน้อยสุดของรอบ (งอสุด)

    @property
    def range(self):
        return self.extension - self.flexion


class CycleTracker:
    def __init__(self, hysteresis=HYSTERESIS, max_gap=MAX_GAP):
        self.hysteresis = hysteresis
        self.max_gap = max_gap
        self.cycles = []
        self._reset()

    def _reset(self):
        self.seeking = None  # "max", "min" หรือยังไม่รู้ทิศ
        self.high = self.low = None
        self.trough = None
        self.missing = 0

    def push(self, angle):
        """ป้อนมุมเข่าทีละเฟรม คืน Cycle เมื่อจบรอบ มิฉะนั้นคืน None"""
        if angle is None:
            self.missing += 1
            if self.missing > self.max_gap:
                self._reset()  # ข้อมูลขาดนานเกินไป ทิ้งรอบที่ค้างอยู่
            return None
        self.missing = 0
        if self.high is None:
            self.high = self.low = angle
            return None
        self.high = max(self.high, angle)
        self.low = min(self.low, angle)

        if self.seeking != "min" and angle < self.high - self.hysteresis:
            finished = None
            if self.seeking == "max" and self.trough is not None:
                finished = Cycle(len(self.cycles) + 1, self.high, self.trough)
                self.cycles.append(finished)
            self.seeking, self.low, self.trough = "min", angle, None
            return finished
        if self.seeking != "max" and angle > self.low + self.hysteresis:
            # จุดต่ำสุดเชื่อถือได้เมื่อเห็นช่วงขาลงมาก่อนแล้วเท่านั้น
            self.trough = self.low if self.seeking == "min" else None
            self.seeking, self.high = "max", angle
        return None

    def average(self, last=5):
        """คืน (เหยียดสุดเฉลี่ย, งอสุดเฉลี่ย, จำนวนรอบที่ใช้) หรือ None"""
        recent = self.cycles[-last:] if last else self.cycles
        if not recent:
            return None
        return (sum(c.extension for c in recent) / len(recent),
                sum(c.flexion for c in recent) / len(recent), len(recent))
