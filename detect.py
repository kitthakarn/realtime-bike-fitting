"""ขั้นหาข้อต่อ: กล้อง/คลิป -> YOLO Pose -> Skeleton บนจอ และบันทึกพิกัดข้อต่อ

รันด้วย .venv-yolo:
    python detect.py --source 0 --side left
    python detect.py --source clip.mp4 --side right
"""
import argparse
import csv
import time
from datetime import datetime
from pathlib import Path

import cv2

from bikefit.angles import JOINTS, MIN_CONFIDENCE
from bikefit.overlay import GREEN, ORANGE, RED, fit_to_screen, skeleton, text
from bikefit.pose_yolo import MODELS, YoloPoseDetector

FIELDS = ["time_ms", *(f"{j}_{k}" for j in JOINTS for k in ("x", "y", "conf")), "valid", "process_ms"]
WINDOW = "YOLO joint detection (press q to quit)"


def view(frame, points, confidence, fps, valid_rate, model_name):
    image, scaled = fit_to_screen(frame, points)
    good = {j: p for j, p in scaled.items() if confidence[j] >= MIN_CONFIDENCE}
    skeleton(image, good, GREEN)
    for joint, (x, y) in good.items():
        text(image, f"{joint} {confidence[joint]:.2f}", (round(x) + 10, round(y) - 8), 0.5, ORANGE)
    lines = [f"model {model_name}", f"FPS {fps:5.1f}",
             f"joints {len(good)}/{len(JOINTS)}", f"usable frames {valid_rate:.1%}"]
    for i, line in enumerate(lines):
        text(image, line, (10, 30 + i * 30))
    if not points:
        text(image, "NO PERSON DETECTED", (10, 30 + len(lines) * 30), color=RED)
    elif len(good) < len(JOINTS):
        missing = ", ".join(j for j in JOINTS if j not in good)
        text(image, f"MISSING: {missing}", (10, 30 + len(lines) * 30), color=RED)
    return image


def main():
    parser = argparse.ArgumentParser(description="Cycling joint detection with YOLO Pose")
    parser.add_argument("--source", default="0", help="หมายเลขเว็บแคม หรือพาธไฟล์วิดีโอ")
    parser.add_argument("--side", required=True, choices=["left", "right"], help="ด้านของร่างกายที่หันเข้ากล้อง")
    parser.add_argument("--model", default=MODELS / "yolo26n-pose.pt")
    parser.add_argument("--output", help="ไฟล์ CSV (ค่าเริ่มต้น data/sessions/detect/detect_<เวลา>_<ด้าน>.csv)")
    parser.add_argument("--no-window", action="store_true", help="ประมวลผลคลิปโดยไม่เปิดหน้าต่าง")
    parser.add_argument("--imgsz", type=int, default=640, help="ขนาดภาพเข้าโมเดล ยิ่งเล็กยิ่งเร็ว")
    args = parser.parse_args()

    is_camera = args.source.isdigit()
    if is_camera and args.no_window:
        parser.error("--no-window ใช้ได้กับไฟล์วิดีโอเท่านั้น")
    detector = YoloPoseDetector(args.model, args.imgsz)
    capture = cv2.VideoCapture(int(args.source) if is_camera else args.source)
    if not capture.isOpened():
        raise SystemExit(f"เปิดแหล่งภาพไม่ได้: {args.source}")
    source_fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
    output = Path(args.output or f"data/sessions/detect/detect_{datetime.now():%Y%m%d_%H%M%S}_{args.side}.csv")
    output.parent.mkdir(parents=True, exist_ok=True)

    frames = valid_frames = 0
    seen = dict.fromkeys(JOINTS, 0)
    fps = 0.0
    try:
        with output.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDS)
            writer.writeheader()
            start = previous = None
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                captured = time.perf_counter()
                points, confidence = detector.detect(frame, args.side)
                done = time.perf_counter()
                if start is None:  # เริ่มจับเวลาหลังเฟรมแรกซึ่งรวมเวลาอุ่นเครื่องโมเดล
                    start = previous = done
                found = [j for j in JOINTS if confidence.get(j, 0.0) >= MIN_CONFIDENCE]
                for joint in found:
                    seen[joint] += 1
                valid = len(found) == len(JOINTS)
                row = {"time_ms": int((captured - start) * 1000) if is_camera else int(frames * 1000 / source_fps),
                       "valid": int(valid), "process_ms": round((done - captured) * 1000, 1)}
                for joint in points:
                    row[f"{joint}_x"] = round(points[joint][0], 1)
                    row[f"{joint}_y"] = round(points[joint][1], 1)
                    row[f"{joint}_conf"] = round(confidence[joint], 3)
                writer.writerow(row)
                frames += 1
                valid_frames += valid

                tick = time.perf_counter()
                if frames > 1:
                    instant = 1 / max(tick - previous, 1e-6)
                    fps = instant if frames == 2 else 0.9 * fps + 0.1 * instant
                previous = tick
                if not args.no_window:
                    cv2.imshow(WINDOW, view(frame, points, confidence, fps, valid_frames / frames,
                                            Path(args.model).stem))
                    wait = 1 if is_camera else max(1, int((start + frames / source_fps - time.perf_counter()) * 1000))
                    if cv2.waitKey(wait) & 0xFF == ord("q"):
                        break
    finally:
        capture.release()
        if not args.no_window:
            cv2.destroyAllWindows()

    if frames < 2:
        raise SystemExit("ได้รับภาพจากแหล่งภาพไม่พอ")
    average = (frames - 1) / (time.perf_counter() - start)
    print(f"เฟรม {frames} | พบครบ 6 ข้อต่อ {valid_frames / frames:.1%} | เฉลี่ย {average:.1f} FPS")
    print("รายข้อต่อ: " + " | ".join(f"{j} {seen[j] / frames:.1%}" for j in JOINTS))
    print(f"บันทึกที่ {output}")


if __name__ == "__main__":
    main()
