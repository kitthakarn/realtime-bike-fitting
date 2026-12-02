"""วาดผลการวัดลงบนภาพสำหรับแสดงบนหน้าจอ"""
import cv2

from bikefit.angles import ANGLES, JOINTS, MIN_CONFIDENCE

SKELETON = (("wrist", "elbow"), ("elbow", "shoulder"), ("shoulder", "hip"),
            ("hip", "knee"), ("knee", "ankle"))
GREEN, RED, ORANGE, WHITE, BLACK = (0, 255, 0), (0, 0, 255), (0, 200, 255), (255, 255, 255), (0, 0, 0)
DISPLAY_HEIGHT = 800
DISPLAY_WIDTH = 1280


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


def knee_trace(frame, history, low=40, high=180):
    """กราฟมุมเข่าย้อนหลังมุมล่างของภาพ ค่าที่ขาดจะเว้นช่วง"""
    height, width = frame.shape[:2]
    w, h = min(360, width - 20), 120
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


def cycle_panel(frame, tracker):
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
    else:
        lines = ["KNEE  cycle --", "waiting for a full", "pedal cycle..."]
    width, height = frame.shape[1], 16 + 28 * len(lines)
    x0 = max(width - 290, 0)
    frame[8:8 + height, x0:width - 8] = frame[8:8 + height, x0:width - 8] // 3
    for i, line in enumerate(lines):
        text(frame, line, (x0 + 10, 34 + i * 28), 0.6, ORANGE if i in (1, 2) else WHITE)


def live_view(frame, points, confidence, shown, fps, history, note="", tracker=None):
    """คืนภาพสำหรับแสดงผลสด shown = มุมที่ผ่านตัวกรองแล้ว"""
    view, scaled = fit_to_screen(frame, points)
    good = {j: p for j, p in scaled.items() if confidence[j] >= MIN_CONFIDENCE}
    skeleton(view, good, GREEN)
    # ตัวเลขมุมข้างจุดยอด
    for name, (_, vertex, _) in ANGLES.items():
        if shown[name] is not None and vertex in good:
            x, y = good[vertex]
            text(view, f"{shown[name]:.0f}", (round(x) + 10, round(y) - 10), 0.9, ORANGE)
    lines = [f"FPS {fps:5.1f}"]
    lines += [f"{name:8s} {'--' if shown[name] is None else f'{shown[name]:5.1f} deg'}" for name in ANGLES]
    if note:
        lines.append(note)
    for i, line in enumerate(lines):
        text(view, line, (10, 30 + i * 30))
    if not points:
        text(view, "NO PERSON DETECTED", (10, 30 + len(lines) * 30), color=RED)
    elif len(good) < len(JOINTS):
        hidden = ", ".join(j for j in JOINTS if j not in good)
        text(view, f"LOW CONFIDENCE: {hidden}", (10, 30 + len(lines) * 30), color=RED)
    knee_trace(view, history)
    if tracker is not None:
        cycle_panel(view, tracker)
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
