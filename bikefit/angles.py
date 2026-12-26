"""คำนวณมุมข้อต่อ 2D จากพิกัดพิกเซล (ไม่ขึ้นกับ MediaPipe)"""
import math

JOINTS = ("shoulder", "elbow", "wrist", "hip", "knee", "ankle")

# ชื่อมุม -> (จุดปลาย A, จุดยอด B, จุดปลาย C)
ANGLES = {
    "knee": ("hip", "knee", "ankle"),
    "elbow": ("shoulder", "elbow", "wrist"),
    "shoulder": ("hip", "shoulder", "elbow"),  # ต้นแขนเทียบลำตัว
}

MIN_CONFIDENCE = 0.5


def angle_deg(a, b, c):
    """มุมภายในที่จุดยอด B (0-180 องศา) คืน None ถ้ามีจุดซ้อนกับจุดยอด

    พิกัดต้องเป็นพิกเซล ถ้าใช้พิกัด 0-1 ของภาพที่ไม่เป็นจัตุรัส มุมจะเพี้ยน
    """
    ux, uy = a[0] - b[0], a[1] - b[1]
    vx, vy = c[0] - b[0], c[1] - b[1]
    norm = math.hypot(ux, uy) * math.hypot(vx, vy)
    if norm == 0:
        return None
    cos = (ux * vx + uy * vy) / norm
    return math.degrees(math.acos(max(-1.0, min(1.0, cos))))


def compute_angles(points, confidence=None, min_confidence=MIN_CONFIDENCE):
    """points: {ชื่อข้อต่อ: (x, y)} ของด้านที่หันเข้ากล้อง

    มุมที่ข้อต่อขาดหรือความเชื่อมั่นต่ำกว่าเกณฑ์จะได้ค่า None
    """
    result = {}
    for name, joints in ANGLES.items():
        usable = all(
            j in points and (confidence is None or confidence.get(j, 0.0) >= min_confidence)
            for j in joints
        )
        result[name] = angle_deg(*(points[j] for j in joints)) if usable else None
    return result


def torso_angle(points, confidence, min_confidence=MIN_CONFIDENCE):
    """มุมลำตัว (เส้นสะโพก-ไหล่) เทียบแนวราบ 0 = ขนานพื้น 90 = ตั้งตรง
    กล้องต้องตั้งได้ระดับ คืน None ถ้าจุดไม่น่าเชื่อถือ"""
    if any(j not in points or confidence[j] < min_confidence for j in ("shoulder", "hip")):
        return None
    dx, dy = (points["shoulder"][i] - points["hip"][i] for i in (0, 1))
    return None if dx == dy == 0 else math.degrees(math.atan2(abs(dy), abs(dx)))
