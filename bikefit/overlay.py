"""วาดผลการวัดลงบนภาพสำหรับแสดงบนหน้าจอ"""
import math

import cv2
import numpy as np

from bikefit import ergonomics
from bikefit.angles import ANGLES, JOINTS, MIN_CONFIDENCE

SKELETON = (("wrist", "elbow"), ("elbow", "shoulder"), ("shoulder", "hip"),
            ("hip", "knee"), ("knee", "ankle"))
GREEN, RED, ORANGE, WHITE, BLACK = (0, 255, 0), (0, 0, 255), (0, 200, 255), (255, 255, 255), (0, 0, 0)
YELLOW = (0, 255, 255)
STATUS_COLOR = {ergonomics.OK: GREEN, ergonomics.NEAR: YELLOW, ergonomics.OUT: RED}
DISPLAY_HEIGHT = 800
DISPLAY_WIDTH = 1280
NARROW_WIDTH = 700  # แคบกว่านี้ตัวหนังสือกับกล่องค่าจะซ้อนกันหรือบังผู้ปั่น
SIDE_BAR = 300


def fit_to_screen(frame, points):
    """ย่อ/ขยายภาพให้พอดีจอ และปรับพิกัดข้อต่อตาม"""
    height, width = frame.shape[:2]
    ratio = min(DISPLAY_HEIGHT / height, DISPLAY_WIDTH / width)
    resized = cv2.resize(frame, (round(width * ratio), round(height * ratio)))
    return resized, {j: (x * ratio, y * ratio) for j, (x, y) in points.items()}


def text(frame, message, position, scale=0.7, color=WHITE):
    for ink, thickness in ((BLACK, 5), (color, 2)):
        cv2.putText(frame, message, position, cv2.FONT_HERSHEY_SIMPLEX, scale, ink, thickness, cv2.LINE_AA)


def skeleton(frame, points, color):
    pixels = {j: (round(x), round(y)) for j, (x, y) in points.items()}
    for a, b in SKELETON:
        if a in pixels and b in pixels:
            cv2.line(frame, pixels[a], pixels[b], color, 3, cv2.LINE_AA)
    for p in pixels.values():
        cv2.circle(frame, p, 6, ORANGE, -1, cv2.LINE_AA)


def add_side_bars(frame, points):
    """ภาพแนวตั้ง: เติมแถบดำสองข้าง ให้ตัวหนังสือและกล่องค่าอยู่นอกภาพผู้ปั่น"""
    if frame.shape[1] >= NARROW_WIDTH:
        return frame, points
    bar = np.zeros((frame.shape[0], SIDE_BAR, 3), frame.dtype)
    return np.hstack([bar, frame, bar]), {j: (x + SIDE_BAR, y) for j, (x, y) in points.items()}


def knee_trace(frame, history, low=40, high=180, max_width=360):
    """กราฟมุมเข่าย้อนหลังมุมล่างของภาพ ค่าที่ขาดจะเว้นช่วง"""
    height, width = frame.shape[:2]
    w, h = min(max_width, width - 20), 120
    x0, y0 = width - w - 10, height - h - 10
    frame[y0:y0 + h, x0:x0 + w] = frame[y0:y0 + h, x0:x0 + w] // 3
    step = w / max(history.maxlen - 1, 1)
    previous = None
    for i, value in enumerate(history):
        if value is None:
            previous = None
            continue
        point = (round(x0 + i * step), round(y0 + h - (min(max(value, low), high) - low) / (high - low) * h))
        if previous:
            cv2.line(frame, previous, point, GREEN, 2, cv2.LINE_AA)
        previous = point
    text(frame, f"knee {low}-{high} deg", (x0 + 6, y0 + 18), 0.5)


def cycle_panel(frame, tracker, mode=ergonomics.COMFORT):
    """กล่องมุมบนขวา: ค่าเข่าเหยียดสุด/งอสุดของรอบล่าสุดและค่าเฉลี่ย"""
    if tracker.cycles:
        last = tracker.cycles[-1]
        extension, flexion, count = tracker.average()
        lines = [f"KNEE  cycle {last.number}",
                 f"max extension {last.extension:5.1f}",
                 f"max flexion   {last.flexion:5.1f}",
                 f"range         {last.range:5.1f}",
                 f"avg of last {count}",
                 f"ext {extension:5.1f}  flex {flexion:5.1f}"]
        low, high = ergonomics.RANGES[mode]["knee"]
        lines.append(f"target ext {low:.0f}-{high:.0f}")
        hint = ergonomics.saddle_hint(last.extension, mode)
        if hint:
            lines.append(hint)
        extension_color = STATUS_COLOR[ergonomics.status("knee", last.extension, mode)]
    else:
        lines = ["KNEE  cycle --", "waiting for a full", "pedal cycle..."]
        extension_color = ORANGE
    width, height = frame.shape[1], 16 + 28 * len(lines)
    x0 = max(width - 290, 0)
    frame[8:8 + height, x0:width - 8] = frame[8:8 + height, x0:width - 8] // 3
    for i, line in enumerate(lines):
        color = extension_color if i == 1 or i == 7 else WHITE
        text(frame, line, (x0 + 10, 34 + i * 28), 0.6, color)


def arc_span(vertex, a, c):
    """มุมเริ่มและมุมจบ (องศา ตามแบบ cv2.ellipse) ของส่วนโค้งภายในที่จุดยอด vertex ระหว่างจุด a กับ c
    ค่าจบ - ค่าเริ่ม = มุมภายใน (0-180)"""
    a1 = math.degrees(math.atan2(a[1] - vertex[1], a[0] - vertex[0]))
    a2 = math.degrees(math.atan2(c[1] - vertex[1], c[0] - vertex[0]))
    diff = (a2 - a1 + 540) % 360 - 180
    return (a1, a1 + diff) if diff >= 0 else (a1 + diff, a1)


def angle_arcs(frame, good, shown, colors=None):
    """วาดส่วนโค้งโปร่งแสงและป้ายองศาที่ข้อต่อแต่ละมุม เฉพาะเมื่อครบ 3 จุดที่เชื่อถือได้
    colors: {ชื่อมุม: สี} ถ้าไม่ระบุใช้สีส้ม"""
    colors = colors or {}
    overlay = frame.copy()
    labels = []
    for name, (first, vertex, last) in ANGLES.items():
        if shown[name] is None or not all(j in good for j in (first, vertex, last)):
            continue
        v, a, c = good[vertex], good[first], good[last]
        shortest = min(math.dist(v, a), math.dist(v, c))
        radius = round(min(max(shortest * 0.4, 18), 70))
        start, end = arc_span(v, a, c)
        center = (round(v[0]), round(v[1]))
        cv2.ellipse(overlay, center, (radius, radius), 0, start, end, colors.get(name, ORANGE), -1, cv2.LINE_AA)
        mid = math.radians((start + end) / 2)
        labels.append((name, center, radius, mid, start, end))
    cv2.addWeighted(overlay, 0.45, frame, 0.55, 0, frame)
    height, width = frame.shape[:2]
    for name, center, radius, mid, start, end in labels:
        color = colors.get(name, ORANGE)
        cv2.ellipse(frame, center, (radius, radius), 0, start, end, color, 2, cv2.LINE_AA)
        message = f"{name.capitalize()} {shown[name]:.0f}"
        (w, h), _ = cv2.getTextSize(message, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        x = round(center[0] + math.cos(mid) * (radius + 12))
        y = round(center[1] + math.sin(mid) * (radius + 12))
        if math.cos(mid) < 0:
            x -= w
        x = min(max(x, 4), width - w - 4)
        y = min(max(y + h // 2, h + 4), height - 4)
        cv2.rectangle(frame, (x - 4, y - h - 4), (x + w + 4, y + 4), BLACK, -1)
        cv2.putText(frame, message, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)


def arc_colors(shown, tracker=None, mode=ergonomics.COMFORT):
    """สีส่วนโค้งตามช่วงการยศาสตร์ ข้อศอกใช้ค่าขณะนั้น
    เข่าเปลี่ยนตลอดรอบปั่น จึงใช้ค่าเหยียดสุดของรอบล่าสุด มุมที่โหมดนั้นไม่มีเกณฑ์คงสีส้ม"""
    colors = {}
    for name in ("elbow", "shoulder"):
        result = ergonomics.status(name, shown.get(name), mode)
        if result:
            colors[name] = STATUS_COLOR[result]
    if tracker is not None and tracker.cycles:
        result = ergonomics.status("knee", tracker.cycles[-1].extension, mode)
        if result:
            colors["knee"] = STATUS_COLOR[result]
    return colors


def live_view(frame, points, confidence, shown, fps, history, note="", tracker=None,
              mode=ergonomics.COMFORT):
    """คืนภาพสำหรับแสดงผลสด shown = มุมที่ผ่านตัวกรองแล้ว"""
    view, scaled = fit_to_screen(frame, points)
    width = view.shape[1]
    view, scaled = add_side_bars(view, scaled)
    padded = view.shape[1] > width
    good = {j: p for j, p in scaled.items() if confidence[j] >= MIN_CONFIDENCE}
    skeleton(view, good, GREEN)
    angle_arcs(view, good, shown, arc_colors(shown, tracker, mode))
    lines = [f"FPS {fps:5.1f}"]
    lines += [f"{name:8s} {'--' if shown[name] is None else f'{shown[name]:5.1f} deg'}" for name in ANGLES]
    if note:
        lines.append(note)
    colors = [WHITE] * len(lines)
    if "torso" in ergonomics.RANGES[mode]:
        value = shown.get("torso")
        low, high = ergonomics.RANGES[mode]["torso"]
        result = ergonomics.status("torso", value, mode)
        lines.append(f"back     {'--' if value is None else f'{value:5.1f}'} ({low:.0f}-{high:.0f})")
        colors.append(STATUS_COLOR[result] if result else WHITE)
    for i, (line, color) in enumerate(zip(lines, colors)):
        text(view, line, (10, 30 + i * 30), color=color)
    if not points:
        text(view, "NO PERSON DETECTED", (10, 30 + len(lines) * 30), color=RED)
    elif len(good) < len(JOINTS):
        hidden = ", ".join(j for j in JOINTS if j not in good)
        text(view, f"LOW CONFIDENCE: {hidden}", (10, 30 + len(lines) * 30), color=RED)
    knee_trace(view, history, max_width=SIDE_BAR - 20 if padded else 360)
    if tracker is not None:
        cycle_panel(view, tracker, mode)
    return view


def compare_view(frame, truth_points, points, truth, predicted, title):
    """ภาพเปรียบเทียบ: แดง = คนกำกับ, เขียว = โมเดล"""
    ratio_points = {f"t_{k}": v for k, v in truth_points.items()} | {f"p_{k}": v for k, v in points.items()}
    view, scaled = fit_to_screen(frame, ratio_points)
    skeleton(view, {k[2:]: v for k, v in scaled.items() if k.startswith("t_")}, RED)
    skeleton(view, {k[2:]: v for k, v in scaled.items() if k.startswith("p_")}, GREEN)
    text(view, title, (10, 30))
    text(view, "red = annotator, green = model", (10, 60), 0.6)
    for i, name in enumerate(ANGLES):
        value = predicted[name]
        if value is None:
            line, color = f"{name:8s} --", WHITE
        else:
            error = abs(value - truth[name])
            line = f"{name:8s} {value:5.1f} vs {truth[name]:5.1f}  err {error:4.1f}"
            color = GREEN if error <= 5 else RED
        text(view, line, (10, 95 + i * 30), color=color)
    return view
