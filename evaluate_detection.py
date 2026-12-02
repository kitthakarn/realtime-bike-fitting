"""วัดคุณภาพการหาข้อต่อของ YOLO Pose เทียบกับจุดที่คนกำกับไว้ใน dataset

    python evaluate_detection.py --model models/yolo26n-pose.pt
"""
import argparse
import csv
import math
import statistics
from pathlib import Path

import cv2

from bikefit.angles import JOINTS, MIN_CONFIDENCE
from bikefit.dataset import image_path, load_bike_types, load_clips
from bikefit.pose_yolo import MODELS, YoloPoseDetector


def report(rows, label):
    print(f"\n== {label} ==")
    print(f"{'joint':9s} {'found':>7s} {'PCK@0.1':>8s} {'PCK@0.2':>8s} {'median err':>11s}")
    for joint in (*JOINTS, "all"):
        subset = [r for r in rows if joint in ("all", r["joint"])]
        found = [r["error"] for r in subset if r["error"] is not None]
        # PCK นับจุดที่หาไม่พบเป็นผิด
        pck = [sum(e <= t for e in found) / len(subset) for t in (0.1, 0.2)]
        print(f"{joint:9s} {len(found) / len(subset):7.1%} {pck[0]:8.1%} {pck[1]:8.1%} "
              f"{statistics.median(found) if found else float('nan'):11.3f}")
    frames = {}
    for r in rows:
        frames[r["frame"]] = frames.get(r["frame"], True) and r["error"] is not None
    print(f"เฟรมที่พบครบ 6 ข้อต่อ: {sum(frames.values()) / len(frames):.1%} (เป้า >= 90%)")


def main():
    parser = argparse.ArgumentParser(description="Evaluate YOLO joint detection")
    parser.add_argument("--data", default="data/datasets/zenodo-20800829")
    parser.add_argument("--model", default=MODELS / "yolo26n-pose.pt")
    parser.add_argument("--imgsz", type=int, default=640, help="ขนาดภาพเข้าโมเดล ยิ่งเล็กยิ่งเร็ว")
    args = parser.parse_args()

    detector = YoloPoseDetector(args.model, args.imgsz)
    types = load_bike_types(args.data)
    rows = []
    for clip in load_clips(args.data):
        for frame in clip["frames"]:
            image = cv2.imread(str(image_path(args.data, frame["index"])))
            if image is None:
                raise SystemExit(f"อ่านภาพไม่ได้: เฟรม {frame['index']}")
            truth = frame["points"]
            torso = math.dist(truth["shoulder"], truth["hip"])
            points, confidence = detector.detect(image, clip["side"])
            for joint in JOINTS:
                found = confidence.get(joint, 0.0) >= MIN_CONFIDENCE
                rows.append({
                    "clip": clip["clip"], "frame": frame["index"], "joint": joint,
                    "bike_type": types.get(clip["clip"], "unknown"),
                    # ความคลาดเป็นสัดส่วนของความยาวลำตัว (ไหล่-สะโพก)
                    "error": math.dist(points[joint], truth[joint]) / torso if found else None,
                })

    report(rows, "ทุกคลิป")
    in_scope = [r for r in rows if r["bike_type"] in ("road", "mtb")]
    if in_scope:
        report(in_scope, "เสือหมอบ + เสือภูเขา")

    output = Path("data/results/detection") / f"detection_{Path(args.model).stem}_{args.imgsz}.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nบันทึกผลรายจุดที่ {output}")


if __name__ == "__main__":
    main()
