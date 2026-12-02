"""อ่าน dataset Zenodo 20800829 (CVAT 1.1 XML)"""
import csv
import xml.etree.ElementTree as ET
from pathlib import Path

from bikefit.angles import JOINTS


def load_clips(root):
    """คืนรายการคลิปตามลำดับ task ใน XML

    เลขเฟรมในไฟล์จริงเรียงต่อกันทั้งชุด (0-479) ไม่ได้เริ่มใหม่ทุกคลิปตามที่ README ของ dataset เขียน
    """
    tree = ET.parse(Path(root) / "annotations.xml").getroot()
    tracks = {t.get("task_id"): t for t in tree.findall("track") if t.find("skeleton") is not None}
    clips = []
    for number, task in enumerate(tree.findall("./meta/project/tasks/task"), start=1):
        frames = []
        occluded = {"left": 0, "right": 0}
        for skeleton in tracks[task.findtext("id")].findall("skeleton"):
            points = {}
            for p in skeleton.findall("points"):
                x, y = map(float, p.get("points").split(","))
                points[p.get("label")] = (x, y, p.get("keyframe") == "1")
                occluded[p.get("label").split("_")[0]] += p.get("occluded") == "1"
            frames.append((int(skeleton.get("frame")), points))
        # ด้านที่หันเข้ากล้องคือด้านที่ถูกบังน้อยกว่า
        side = min(occluded, key=occluded.get)
        clips.append({
            "clip": number,
            "side": side,
            "frames": [
                {
                    "index": index,
                    "points": {j: points[f"{side}_{j}"][:2] for j in JOINTS},
                    "manual": {j: points[f"{side}_{j}"][2] for j in JOINTS},
                }
                for index, points in sorted(frames, key=lambda f: f[0])
            ],
        })
    return clips


def load_bike_types(root):
    path = Path(root) / "bike_types.csv"
    if not path.is_file():
        return {}
    with path.open(newline="", encoding="utf-8-sig") as f:
        return {int(r["clip"]): r["bike_type"] for r in csv.DictReader(f)}


def image_path(root, index):
    return Path(root) / "images" / "default" / f"frame_{index:06d}.PNG"
