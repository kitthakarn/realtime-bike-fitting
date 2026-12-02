"""เทียบมุมจาก MediaPipe กับมุมจากจุดที่คนกำกับไว้ใน dataset

    python evaluate.py
"""
import argparse
import csv
import statistics
from pathlib import Path

import cv2

from bikefit.angles import ANGLES, compute_angles
from bikefit.dataset import image_path, load_bike_types, load_clips
from bikefit.overlay import compare_view

DEFAULT_MODEL = Path(__file__).resolve().parent / "models" / "pose_landmarker_full.task"


def create_detector(model_path):
    """เลือกไลบรารีจากนามสกุลไฟล์โมเดล: .pt = YOLO, อื่น ๆ = MediaPipe"""
    if Path(model_path).suffix == ".pt":
        from bikefit.pose_yolo import YoloPoseDetector
        return YoloPoseDetector(model_path)
    from bikefit.pose import PoseDetector
    return PoseDetector(model_path, video=False)


def summarize(rows, label):
    print(f"\n== {label} ==")
    if not rows:
        print("ไม่มีข้อมูล")
        return
    print(f"{'angle':9s} {'frames':>7s} {'usable':>7s} {'MAE':>7s} {'median':>7s} {'<=5deg':>7s}")
    for name in ANGLES:
        subset = [r for r in rows if r["angle"] == name]
        errors = [r["error"] for r in subset if r["error"] is not None]
        if not errors:
            print(f"{name:9s} {len(subset):7d} {'0.0%':>7s}")
            continue
        print(f"{name:9s} {len(subset):7d} {len(errors) / len(subset):7.1%} "
              f"{statistics.mean(errors):7.2f} {statistics.median(errors):7.2f} "
              f"{sum(e <= 5 for e in errors) / len(errors):7.1%}")


def main():
    parser = argparse.ArgumentParser(description="Evaluate angle error on the cycling dataset")
    parser.add_argument("--data", default="data/zenodo-20800829")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--output", default="results/evaluation.csv")
    parser.add_argument("--show", action="store_true", help="แสดงภาพเปรียบเทียบบนจอ (q ออก, space หยุดชั่วคราว)")
    parser.add_argument("--delay", type=int, default=150, help="เวลาแสดงต่อภาพเมื่อใช้ --show (ms)")
    args = parser.parse_args()

    clips = load_clips(args.data)
    types = load_bike_types(args.data)
    rows = []
    with create_detector(args.model) as detector:
        for clip in clips:
            for frame in clip["frames"]:
                path = image_path(args.data, frame["index"])
                image = cv2.imread(str(path))
                if image is None:
                    raise SystemExit(f"อ่านภาพไม่ได้: {path}")
                truth = compute_angles(frame["points"])
                points, confidence = detector.detect(image, clip["side"])
                predicted = compute_angles(points, confidence)
                if args.show:
                    title = f"clip {clip['clip']}/{len(clips)}  {types.get(clip['clip'], '')}  {clip['side']} side"
                    cv2.imshow("Evaluate", compare_view(image, frame["points"], points, truth, predicted, title))
                    key = cv2.waitKey(args.delay) & 0xFF
                    if key == ord(" "):
                        key = cv2.waitKey(0) & 0xFF
                    if key == ord("q"):
                        raise SystemExit("หยุดการประเมินตามคำสั่ง (ไม่บันทึกผล)")
                for name, joints in ANGLES.items():
                    error = None if predicted[name] is None else abs(predicted[name] - truth[name])
                    rows.append({
                        "clip": clip["clip"], "frame": frame["index"], "side": clip["side"],
                        "bike_type": types.get(clip["clip"], "unknown"), "angle": name,
                        "truth": truth[name], "predicted": predicted[name], "error": error,
                        "manual": int(all(frame["manual"][j] for j in joints)),
                    })
            print(f"คลิป {clip['clip']}/{len(clips)} เสร็จ", flush=True)

    summarize(rows, "ทุกคลิป")
    summarize([r for r in rows if r["manual"]], "เฉพาะเฟรมที่คนวางจุดเอง")
    for bike_type in sorted({r["bike_type"] for r in rows}):
        summarize([r for r in rows if r["bike_type"] == bike_type], f"จักรยาน: {bike_type}")

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nบันทึกผลรายเฟรมที่ {output}")


if __name__ == "__main__":
    main()
