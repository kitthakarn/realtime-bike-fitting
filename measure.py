"""วัดมุมจากเว็บแคมหรือคลิปวิดีโอ แสดง Skeleton และบันทึก CSV

ตัวอย่าง:
    python measure.py --source 0 --side left
    python measure.py --source clip.mp4 --side right --no-window
"""
import argparse
import csv
import time
from datetime import datetime
from pathlib import Path
from statistics import median

import cv2

from bikefit import ergonomics
from bikefit.angles import ANGLES
from bikefit.detectors import DEFAULT_MODEL, create_detector
from bikefit.engine import Measurer
from bikefit.markers import COLORS
from bikefit.overlay import live_view

FIELDS = ["time_ms", "knee_deg", "elbow_deg", "shoulder_deg", "torso_deg", "confidence", "valid", "process_ms"]
WINDOW = "Bike fit (press q to quit)"


def main():
    parser = argparse.ArgumentParser(description="Measure cycling joint angles")
    parser.add_argument("--source", default="0", help="หมายเลขเว็บแคม หรือพาธไฟล์วิดีโอ")
    parser.add_argument("--side", required=True, choices=["left", "right"], help="ด้านของร่างกายที่หันเข้ากล้อง")
    parser.add_argument("--mode", choices=list(ergonomics.RANGES), default=ergonomics.COMFORT,
                        help="เสือหมอบ: comfort, medium, aero | เสือภูเขา: mtb")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="ไฟล์ .task ของ MediaPipe หรือ .pt ของ YOLO (ต้องรันด้วย .venv-yolo)")
    parser.add_argument("--output", help="ไฟล์ CSV (ค่าเริ่มต้น data/sessions/measure/<เวลา>_<ด้าน>.csv)")
    parser.add_argument("--markers", choices=list(COLORS), help="สีสติกเกอร์ที่ติดบนข้อต่อ ใช้ตำแหน่งสติกเกอร์แทนจุดของโมเดล")
    parser.add_argument("--save", help="บันทึกภาพพร้อมเส้นเป็นวิดีโอ .mp4 เล่นได้ลื่นตามความเร็วจริง")
    parser.add_argument("--no-window", action="store_true", help="ประมวลผลคลิปโดยไม่เปิดหน้าต่าง")
    parser.add_argument("--knee-offset", type=float,
                        help="หักค่าเอนเอียงมุมเข่าบนจอ (องศา) ไม่ระบุ = ใช้ค่าของโมเดลนั้น, 0 = ค่าดิบ ไฟล์ CSV เก็บค่าดิบเสมอ")
    args = parser.parse_args()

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
    torso_values = []
    video = None
    try:
        with create_detector(args.model, video=True) as detector, output.open("w", newline="", encoding="utf-8") as f:
            measurer = Measurer(detector, args.model, args.side, args.mode, args.markers, args.knee_offset)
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

                result = measurer.process(frame, now_ms)
                angles, torso, shown = result["angles"], result["torso"], result["shown"]
                if torso is not None:
                    torso_values.append(torso)
                process_ms = (time.perf_counter() - captured) * 1000
                valid = all(v is not None for v in angles.values())
                writer.writerow({
                    "time_ms": now_ms,
                    **{f"{n}_deg": "" if angles[n] is None else round(angles[n], 2) for n in ANGLES},
                    "torso_deg": "" if torso is None else round(torso, 2),
                    "confidence": round(result["lowest"], 3),
                    "valid": int(valid),
                    "process_ms": round(process_ms, 1),
                })
                frames += 1
                valid_frames += valid

                tick = time.perf_counter()
                instant = 1 / max(tick - previous, 1e-6)
                fps = instant if frames == 1 else 0.9 * fps + 0.1 * instant
                previous = tick

                if args.save or not args.no_window:
                    # ภาพที่แสดงช้ากว่าล่าสุด 3 เฟรม ตรงกับค่ามุมที่กรองแล้ว
                    note = f"{args.mode.upper()} | {Path(args.model).stem}"
                    if args.markers:
                        note += f" | {args.markers} markers"
                    if result["offset"]:
                        note += f" | knee -{result['offset']:g}"
                    view = live_view(result["image"], result["drawn"], result["scores"], shown, fps,
                                     measurer.history, note, measurer.tracker, args.mode)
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
    summary = measurer.tracker.average(last=None)
    marker_hits = measurer.marker_hits
    if args.markers:
        print("เจอสติกเกอร์ (% ของเฟรม): " + " | ".join(f"{j} {n / frames:.0%}" for j, n in marker_hits.items()))
    if args.markers and not any(marker_hits.values()):
        print(f"ไม่พบสติกเกอร์สี {args.markers} เลย ใช้จุดของโมเดลทั้งหมด")
    print(f"มุมเข่าบนจอหักค่าเอนเอียง {measurer.offset:g} องศา (CSV เป็นค่าดิบ)")
    if summary:
        extension, flexion, count = summary
        print(f"มุมเข่าเฉลี่ย {count} รอบ: เหยียดสุด {extension:.1f} | งอสุด {flexion:.1f} องศา")
    else:
        print("ยังจับรอบการปั่นไม่ได้")
    ranges = ergonomics.RANGES[args.mode]
    print(f"โหมด {args.mode}: เข่าเหยียดสุดเป้าหมาย {ranges['knee'][0]:.0f}-{ranges['knee'][1]:.0f} องศา"
          + (f" | {ergonomics.saddle_hint(extension, args.mode) or 'in range'}" if summary else ""))
    if "torso" in ranges and torso_values:
        middle = median(torso_values)
        print(f"มุมลำตัวเทียบแนวราบ (ค่ากลาง) {middle:.1f} องศา | เป้าหมาย {ranges['torso'][0]:.0f}-{ranges['torso'][1]:.0f}"
              f" | {ergonomics.status('torso', middle, args.mode)}")
    print(f"บันทึกที่ {output}")


if __name__ == "__main__":
    main()
