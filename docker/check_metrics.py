"""Compare AB3DMOT KITTI val evaluation summaries with the table in docs/KITTI.md.

Usage: python3 check_metrics.py <results/KITTI dir>
Prints one line per (setting, class) and exits 0 when every metric matches.
"""
import os
import re
import sys

# docs/KITTI.md, "PointRCNN + AB3DMOT (KITTI val set)":
# sAMOTA, MOTA, MOTP (percent), IDS, FRAG, FP, FN
EXPECTED = {
    ("pointrcnn_val_H1", "eval3D", "0.25"): {
        "car": (93.34, 86.47, 79.40, 0, 15, 368, 766),
        "pedestrian": (82.73, 73.86, 67.58, 4, 62, 589, 1965),
        "cyclist": (93.78, 84.79, 77.23, 1, 3, 114, 90),
    },
    ("pointrcnn_val_H1", "eval3D", "0.5"): {
        "car": (92.57, 84.81, 79.82, 0, 49, 456, 817),
        "pedestrian": (77.68, 68.19, 68.55, 2, 132, 888, 2223),
        "cyclist": (92.05, 83.38, 77.52, 1, 5, 124, 99),
    },
    ("pointrcnn_Car_val_H1", "eval3D", "0.7"): {
        "car": (74.96, 62.48, 82.64, 0, 173, 1065, 2079),
    },
    ("pointrcnn_val_H1", "eval2D", "0.5"): {
        "car": (93.08, 85.98, 86.95, 2, 25, 394, 779),
        "pedestrian": (69.70, 60.41, 67.18, 119, 477, 1075, 2681),
        "cyclist": (91.62, 83.01, 85.55, 0, 7, 130, 99),
    },
}
NAMES = ("sAMOTA", "MOTA", "MOTP", "IDS", "FRAG", "FP", "FN")
TOL = 0.015  # table is rounded to two decimals
ENTRY = {
    "MOTA": "Multiple Object Tracking Accuracy (MOTA)",
    "MOTP": "Multiple Object Tracking Precision (MOTP)",
    "IDS": "ID-switches",
    "FRAG": "Fragmentations",
    "FP": "False Positives",
    "FN": "False Negatives",
}


def parse_summary(path):
    with open(path) as handle:
        text = handle.read()
    best = text.rsplit("evaluation: best results with single threshold", 1)[1]
    values = {}
    for key, label in ENTRY.items():
        match = re.search(re.escape(label) + r"\s+(-?[\d.]+)", best)
        values[key] = float(match.group(1))
    samota = re.search(r"sAMOTA\s+AMOTA\s+AMOTP\s*\n\s*(-?[\d.]+)", text)
    values["sAMOTA"] = float(samota.group(1)) * 100.0
    values["MOTA"] *= 100.0
    values["MOTP"] *= 100.0
    return values


def main(results_dir, setting_tag):
    ok = True
    checked = 0
    for (sha, suffix, thres), classes in EXPECTED.items():
        tag = "%s_%s" % (suffix[-2:], thres)
        if setting_tag and tag != setting_tag:
            continue
        summary_dir = os.path.join(results_dir, "%s_%s" % (sha, tag))
        for cls, ref in classes.items():
            path = os.path.join(summary_dir, "summary_%s_average_%s.txt" % (cls, suffix))
            if not os.path.isfile(path):
                print("[check] %s %s %s: MISSING %s" % (suffix, thres, cls, path))
                ok = False
                continue
            got = parse_summary(path)
            diffs = []
            for name, want in zip(NAMES, ref):
                if abs(got[name] - want) > (TOL if isinstance(want, float) else 0.5):
                    diffs.append("%s %.2f != %s" % (name, got[name], want))
            checked += 1
            line = " ".join("%s=%.2f" % (n, got[n]) if n in ("sAMOTA", "MOTA", "MOTP")
                            else "%s=%d" % (n, got[n]) for n in NAMES)
            status = "match" if not diffs else "DIFF (" + "; ".join(diffs) + ")"
            print("[check] %s IoU %-4s %-10s %s -> %s" % (suffix, thres, cls, line, status))
            ok = ok and not diffs
    print("[check] %d class/setting rows compared with docs/KITTI.md" % checked)
    return 0 if ok and checked else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else ""))
