#!/usr/bin/env python
"""Collect metrics.json files into the report tables (Markdown + CSV).

  python scripts/aggregate.py outputs/C1_knn outputs/C3_robust_transfer ... --out results/
Rows = configs, columns = mean metrics overall and per pose-difference bin.
"""
import argparse
import csv
import glob
import json
import os
from collections import defaultdict

import numpy as np

COLS = ["chamfer_cm", "p2s_cm", "normal_err", "joint_chamfer_cm", "icp_chamfer_cm",
        "pen_rate", "pen_depth_max_cm", "stretched_frac", "edge_ratio_p99",
        "volume_change_rel", "bodyonly_chamfer_cm", "bodyonly_p2s_cm"]
SRC_COLS = ["chamfer_cm", "p2s_cm", "normal_err", "icp_chamfer_cm"]


def mean(xs):
    xs = [x for x in xs if x is not None and np.isfinite(x)]
    return float(np.mean(xs)) if xs else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rows, src_rows = [], []
    for run in a.runs:
        files = sorted(glob.glob(os.path.join(run, "*", "metrics.json")))
        if not files:
            continue
        name = os.path.basename(os.path.normpath(run))
        per_bin = defaultdict(lambda: defaultdict(list))
        src = defaultdict(list)
        vram, wall = [], []
        for fp in files:
            m = json.load(open(fp))
            for k in SRC_COLS:
                src[k].append(m["source"].get(k))
            for b, t in m["targets"].items():
                for k in COLS:
                    per_bin[b][k].append(t.get(k))
                    per_bin["all"][k].append(t.get(k))
            vram.append(m["compute"]["peak_vram_gb"])
            wall.append(m["compute"]["wall_s"])
        for b in ["all"] + sorted(k for k in per_bin if k != "all"):
            rows.append({"config": name, "bin": b, "n": len(per_bin[b]["chamfer_cm"]),
                         **{k: mean(per_bin[b][k]) for k in COLS},
                         "peak_vram_gb": max(vram), "sec_per_sample": mean(wall),
                         "gpu_hours_total": sum(wall) / 3600})
        src_rows.append({"config": name, "n": len(files), **{k: mean(src[k]) for k in SRC_COLS}})

    def write(rows, stem):
        if not rows:
            return
        keys = list(rows[0].keys())
        with open(os.path.join(a.out, stem + ".csv"), "w", newline="") as f:
            w = csv.DictWriter(f, keys)
            w.writeheader()
            w.writerows(rows)
        with open(os.path.join(a.out, stem + ".md"), "w") as f:
            f.write("| " + " | ".join(keys) + " |\n|" + "---|" * len(keys) + "\n")
            for r in rows:
                f.write("| " + " | ".join(f"{v:.3f}" if isinstance(v, float) else str(v) for v in r.values()) + " |\n")
        print(open(os.path.join(a.out, stem + ".md")).read())

    write(rows, "trackC_targets")
    write(src_rows, "stage1_source")


if __name__ == "__main__":
    main()
