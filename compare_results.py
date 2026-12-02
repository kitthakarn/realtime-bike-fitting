"""เทียบผลจาก evaluate.py หลายโมเดล: python compare_results.py data/results/angles/*.csv"""
import csv
import glob
import statistics
import sys
from pathlib import Path

from bikefit.angles import ANGLES

GROUPS = {"road": {"road"}, "mtb": {"mtb"}, "road+mtb": {"road", "mtb"},
          "all": None}


def metrics(rows):
    done = [r for r in rows if r["predicted"]]
    if not done:
        return None
    signed = [(r["clip"], float(r["predicted"]) - float(r["truth"])) for r in done]
    # หักค่าเอนเอียงคงที่ที่ประมาณจากคลิปอื่น (leave-one-clip-out)
    corrected = []
    for clip in {c for c, _ in signed}:
        others = [d for c, d in signed if c != clip]
        if others:
            bias = statistics.mean(others)
            corrected += [abs(d - bias) for c, d in signed if c == clip]
    return {
        "usable": len(done) / len(rows),
        "mae": statistics.mean(abs(d) for _, d in signed),
        "bias": statistics.mean(d for _, d in signed),
        "corrected": statistics.mean(corrected) if corrected else float("nan"),
    }


def main():
    files = [f for pattern in sys.argv[1:] for f in sorted(glob.glob(pattern))]
    if not files:
        raise SystemExit(__doc__)
    tables = {Path(f).stem: list(csv.DictReader(open(f, encoding="utf-8"))) for f in files}
    for group, types in GROUPS.items():
        print(f"\n== {group} ==")
        print(f"{'model':24s} {'angle':9s} {'usable':>7s} {'MAE':>7s} {'bias':>7s} {'MAE-bias':>9s}")
        for angle in ANGLES:
            for model, rows in tables.items():
                m = metrics([r for r in rows if r["angle"] == angle
                             and (types is None or r["bike_type"] in types)])
                if m:
                    print(f"{model:24s} {angle:9s} {m['usable']:7.1%} {m['mae']:7.2f} "
                          f"{m['bias']:+7.2f} {m['corrected']:9.2f}")


if __name__ == "__main__":
    main()
