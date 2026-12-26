"""วัดมุมจากเว็บแคมหรือคลิปวิดีโอ แสดง Skeleton และบันทึก CSV

ตัวอย่าง:
    python measure.py --source 0 --side left
    python measure.py --source clip.mp4 --side right --no-window
"""
import argparse
import csv
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import cv2

from bikefit.angles import ANGLES, JOINTS, compute_angles
from bikefit.calibration import knee_offset
from bikefit.cycles import CycleTracker
from bikefit.detectors import DEFAULT_MODEL, create_detector
from bikefit.filters import LiveFilter
from bikefit.markers import COLORS, MarkerTracker
from bikefit.overlay import live_view
from bikefit.smoothing import PointSmoother

FIELDS = ["time_ms", "knee_deg", "elbow_deg", "shoulder_deg", "confidence", "valid", "process_ms"]
WINDOW = "Bike fit (press q to quit)"


def main():
    parser = argparse.ArgumentParser(description="Measure cycling joint angles")
    parser.add_argument("--source", default="0", help="หมายเลขเว็บแคม หรือพาธไฟล์วิดีโอ")
    parser.add_argument("--side", required=True, choices=["left", "right"], help="ด้านของร่างกายที่หันเข้ากล้อง")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="ไฟล์ .task ของ MediaPipe หรือ .pt ของ YOLO (ต้องรันด้วย .venv-yolo)")
    parser.add_argument("--output", help="ไฟล์ CSV (ค่าเริ่มต้น data/sessions/measure/<เวลา>_<ด้าน>.csv)")
    parser.add_argument("--markers", choices=list(COLORS), help="สีสติกเกอร์ที่ติดบนข้อต่อ ใช้ตำแหน่งสติกเกอร์แทนจุดของโมเดล")
    parser.add_argument("--save", help="บันทึกภาพพร้อมเส้นเป็นวิดีโอ .mp4 เล่นได้ลื่นตามความเร็วจริง")
    parser.add_argument("--no-window", action="store_true", help="ประมวลผลคลิปโดยไม่เปิดหน้าต่าง")
    parser.add_argument("--knee-offset", type=float,
                        help="หักค่าเอนเอียงมุมเข่าบนจอ (องศา) ไม่ระบุ = ใช้ค่าของโมเดลนั้น, 0 = ค่าดิบ ไฟล์ CSV เก็บค่าดิบเสมอ")
    args = parser.parse_args()
    if args.knee_offset is None:
        # ค่าแก้สอบเทียบจากจุดของโมเดล ใช้กับจุดสติกเกอร์ไม่ได้
        args.knee_offset = 0.0 if args.markers else knee_offset(args.model)

    is_camera = args.source.isdigit()
    if is_camera and args.no_window:
        parser.error("--no-window ใช้ได้กับไฟล์วิดีโอเท่านั้น")
    capture = cv2.VideoCapture(int(args.source) if is_camera else args.source)
    if not capture.isOpened():
        raise SystemExit(f"เปิดแหล่งภาพไม่ได้: {args.source}")
    source_fps = capture.get(cv2.CAP_PROP_FPS) or 30.0

    output = Path(args.output or f"data/sessions/measure/{datetime.now():%Y%m%d_%H%M%S}_{args.side}.csv")
    output.parent.mkdir(parents=True, exist_ok=True)

    frames = valid_frames = 0
    last_ms = -1
    fps = 0.0
    filters = {name: LiveFilter() for name in ANGLES}
    history = deque(maxlen=150)
    tracker = CycleTracker()
    smoother = PointSmoother()
    video = None
    markers = MarkerTracker(args.markers) if args.markers else None
    marker_hits = dict.fromkeys(JOINTS, 0)
    try:
        with create_detector(args.model, video=True) as detector, output.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDS)
            writer.writeheader()
            start = previous = time.perf_counter()
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                captured = time.perf_counter()
                # MediaPipe โหมดวิดีโอต้องได้เวลาที่เพิ่มขึ้นเสมอ
                now_ms = int((captured - start) * 1000) if is_camera else int(frames * 1000 / source_fps)
                now_ms = max(now_ms, last_ms + 1)
                last_ms = now_ms

                points, confidence = detector.detect(frame, args.side, now_ms)
                if markers:
                    points, confidence, found = markers.apply(frame, points, confidence)
                    for joint in found:
                        marker_hits[joint] += 1
                angles = compute_angles(points, confidence)
                process_ms = (time.perf_counter() - captured) * 1000
                lowest = min(confidence.values()) if confidence else 0.0
                valid = all(v is not None for v in angles.values())
                writer.writerow({
                    "time_ms": now_ms,
                    **{f"{n}_deg": "" if angles[n] is None else round(angles[n], 2) for n in ANGLES},
                    "confidence": round(lowest, 3),
                    "valid": int(valid),
                    "process_ms": round(process_ms, 1),
                })
                frames += 1
                valid_frames += valid

                tick = time.perf_counter()
                instant = 1 / max(tick - previous, 1e-6)
                fps = instant if frames == 1 else 0.9 * fps + 0.1 * instant
                previous = tick

                shown = {name: filters[name].push(angles[name]) for name in ANGLES}
                if shown["knee"] is not None:
                    shown["knee"] -= args.knee_offset
                history.append(shown["knee"])
                tracker.push(shown["knee"])

                if args.save or not args.no_window:
                    # ภาพที่แสดงช้ากว่าล่าสุด 3 เฟรม ตรงกับค่ามุมที่กรองแล้ว
                    image, drawn, scores = smoother.push(frame, points, confidence)
                    note = f"model {Path(args.model).stem}"
                    if markers:
                        note += f" | {args.markers} markers"
                    if args.knee_offset:
                        note += f" | knee -{args.knee_offset:g}"
                    view = live_view(image, drawn, scores, shown, fps, history, note, tracker)
                    if args.save:
                        if video is None:
                            Path(args.save).parent.mkdir(parents=True, exist_ok=True)
                            video = cv2.VideoWriter(args.save, cv2.VideoWriter_fourcc(*"mp4v"), source_fps,
                                                    (view.shape[1], view.shape[0]))
                        video.write(view)
                if not args.no_window:
                    cv2.imshow(WINDOW, view)
                    # คลิปวิดีโอเล่นตามความเร็วจริง ส่วนกล้องไม่ต้องรอ
                    wait = 1 if is_camera else max(1, int((start + frames / source_fps - time.perf_counter()) * 1000))
                    if cv2.waitKey(wait) & 0xFF == ord("q"):
                        break
    finally:
        capture.release()
        if video is not None:
            video.release()
        if not args.no_window:
            cv2.destroyAllWindows()

    if not frames:
        raise SystemExit("ไม่ได้รับภาพจากแหล่งภาพเลย")
    elapsed = time.perf_counter() - start
    print(f"เฟรม {frames} | ใช้ได้ครบ 3 มุม {valid_frames / frames:.1%} | เฉลี่ย {frames / elapsed:.1f} FPS")
    summary = tracker.average(last=None)
    if markers:
        print("เจอสติกเกอร์ (% ของเฟรม): " + " | ".join(f"{j} {n / frames:.0%}" for j, n in marker_hits.items()))
    print(f"มุมเข่าบนจอหักค่าเอนเอียง {args.knee_offset:g} องศา (CSV เป็นค่าดิบ)")
    if summary:
        extension, flexion, count = summary
        print(f"มุมเข่าเฉลี่ย {count} รอบ: เหยียดสุด {extension:.1f} | งอสุด {flexion:.1f} องศา")
    else:
        print("ยังจับรอบการปั่นไม่ได้")
    print(f"บันทึกที่ {output}")


if __name__ == "__main__":
    main()
