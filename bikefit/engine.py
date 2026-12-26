"""ขั้นตอนวัดต่อหนึ่งเฟรมและสรุปเซสชัน ใช้ร่วมกันระหว่าง measure.py และหน้าเว็บ"""
from collections import deque
from pathlib import Path
from statistics import mean, median

from bikefit import ergonomics
from bikefit.angles import ANGLES, JOINTS, compute_angles, torso_angle
from bikefit.calibration import screen_offset
from bikefit.cycles import CycleTracker
from bikefit.filters import LiveFilter
from bikefit.markers import MarkerTracker
from bikefit.smoothing import PointSmoother


class Measurer:
    def __init__(self, detector, model, side, mode=ergonomics.COMFORT, markers=None, knee_offset=None):
        self.detector, self.model, self.side, self.mode = detector, model, side, mode
        self.fixed_offset = knee_offset  # None = เลือกตามโมเดลและสติกเกอร์
        self.markers = MarkerTracker(markers) if markers else None
        self.marker_hits = dict.fromkeys(JOINTS, 0)
        self.filters = {name: LiveFilter() for name in (*ANGLES, "torso")}
        self.smoother = PointSmoother()
        self.tracker = CycleTracker()
        self.history = deque(maxlen=150)
        self.frames = self.valid_frames = 0
        self.values = {name: [] for name in ("elbow", "shoulder", "torso", "confidence")}
        self.offset = 0.0

    def process(self, frame, now_ms):
        """คืน dict: angles (ค่าดิบ), torso, confidence, shown (ค่าบนจอ) และ image/points/scores
        ที่จะวาด (ช้ากว่าเฟรมล่าสุด 3 เฟรม ตรงกับค่าที่กรองแล้ว)"""
        points, confidence = self.detector.detect(frame, self.side, now_ms)
        if self.markers:
            points, confidence, found = self.markers.apply(frame, points, confidence)
            for joint in found:
                self.marker_hits[joint] += 1
        angles = compute_angles(points, confidence)
        torso = torso_angle(points, confidence)
        lowest = min(confidence.values()) if confidence else 0.0

        shown = {name: self.filters[name].push(angles[name]) for name in ANGLES}
        shown["torso"] = self.filters["torso"].push(torso)
        self.offset = self.fixed_offset
        if self.offset is None:
            self.offset = screen_offset(self.model, bool(self.markers) and self.markers.has_sticker("knee"))
        if shown["knee"] is not None:
            shown["knee"] -= self.offset
        self.history.append(shown["knee"])
        self.tracker.push(shown["knee"])

        self.frames += 1
        self.valid_frames += all(v is not None for v in angles.values())
        for name, value in (("elbow", angles["elbow"]), ("shoulder", angles["shoulder"]),
                            ("torso", torso), ("confidence", lowest if points else None)):
            if value is not None:
                self.values[name].append(value)
        image, drawn, scores = self.smoother.push(frame, points, confidence)
        return {"angles": angles, "torso": torso, "lowest": lowest, "points": points, "shown": shown,
                "offset": self.offset, "image": image, "drawn": drawn, "scores": scores}

    def summary(self, duration_s=0, source=""):
        """สรุปสำหรับบันทึกเซสชัน ค่าที่วัดไม่ได้เป็น None"""
        cycle = self.tracker.average(last=None)

        def rounded(name, function=median, digits=1):
            return round(function(self.values[name]), digits) if self.values[name] else None

        return {
            "duration_s": int(duration_s), "mode": self.mode, "side": self.side, "source": source,
            "model": Path(self.model).stem,
            "cycles": cycle[2] if cycle else 0,
            "knee_extension": round(cycle[0], 1) if cycle else None,
            "knee_flexion": round(cycle[1], 1) if cycle else None,
            "elbow": rounded("elbow"), "shoulder": rounded("shoulder"), "torso": rounded("torso"),
            "confidence": rounded("confidence", mean, 3),
            "valid": round(self.valid_frames / self.frames, 3) if self.frames else 0.0,
        }
