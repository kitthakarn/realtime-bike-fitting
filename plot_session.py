"""พล็อตกราฟมุมตามเวลาจาก CSV: python plot_session.py data/sessions/measure/xxx.csv"""
import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt

from bikefit.angles import ANGLES
from bikefit.filters import smooth


def main():
    parser = argparse.ArgumentParser(description="Plot joint angles from a session CSV")
    parser.add_argument("csv_file")
    parser.add_argument("--save", help="บันทึกเป็นไฟล์ภาพแทนการเปิดหน้าต่าง")
    args = parser.parse_args()

    with open(args.csv_file, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    seconds = [int(r["time_ms"]) / 1000 for r in rows]
    figure, axes = plt.subplots(len(ANGLES), 1, sharex=True, figsize=(12, 7))
    for axis, name in zip(axes, ANGLES):
        # ค่าที่ขาดเป็น NaN เพื่อให้กราฟเว้นช่วง ไม่ลากเส้นข้าม
        raw = [float(r[f"{name}_deg"]) if r[f"{name}_deg"] else None for r in rows]
        for values, label, style in ((raw, "raw", {"alpha": 0.35}), (smooth(raw), "filtered", {})):
            axis.plot(seconds, [float("nan") if v is None else v for v in values], label=label, **style)
        axis.legend(loc="upper right")
        axis.set_ylabel(f"{name} (deg)")
        axis.grid(alpha=0.3)
    axes[-1].set_xlabel("time (s)")
    figure.suptitle(Path(args.csv_file).name)
    figure.tight_layout()
    if args.save:
        figure.savefig(args.save, dpi=120)
    else:
        plt.show()


if __name__ == "__main__":
    main()
