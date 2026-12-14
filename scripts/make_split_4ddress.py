#!/usr/bin/env python
"""Build the Track C evaluation split from a 4D-Dress download.

For each selected take:
  * source frame = the frame closest to a neutral standing pose (smallest body-pose norm)
  * 3 target frames with small / medium / large pose difference to the source
    (quantiles of the mean per-joint geodesic angle)
Writes one line per sample:
  <subject>/<outfit>/<take> <src_frame> <camera> small:<f> medium:<f> large:<f>

Usage:
  python scripts/make_split_4ddress.py --root /data/4D-DRESS --n_takes 40 --out splits/4ddress_trackC.txt
"""
import argparse
import os
import random
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from animrig.body.rotations import axis_angle_to_matrix  # noqa: E402
from animrig.data import fourddress as D  # noqa: E402


def pose_distance(a, b):
    """Mean geodesic angle (degrees) over the 21 body joints."""
    Ra = axis_angle_to_matrix(torch.as_tensor(a["body_pose"]).reshape(-1, 3))
    Rb = axis_angle_to_matrix(torch.as_tensor(b["body_pose"]).reshape(-1, 3))
    tr = (Ra.transpose(1, 2) @ Rb).diagonal(dim1=1, dim2=2).sum(-1)
    ang = torch.arccos(((tr - 1) / 2).clamp(-1, 1))
    return float(torch.rad2deg(ang).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--n_takes", type=int, default=40)
    ap.add_argument("--camera", default="0004")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--frame_stride", type=int, default=5, help="subsample frames when searching")
    ap.add_argument("--out", default="splits/4ddress_trackC.txt")
    args = ap.parse_args()

    takes = D.list_takes(args.root)
    print(f"found {len(takes)} takes")
    random.Random(args.seed).shuffle(takes)
    # balance Inner / Outer outfits and subjects
    seen_subj_outfit, chosen = set(), []
    for t in takes:
        key = (t.subject, t.outfit)
        if key in seen_subj_outfit:
            continue
        seen_subj_outfit.add(key)
        chosen.append(t)
        if len(chosen) >= args.n_takes:
            break

    lines = []
    for t in chosen:
        frames = D.list_frames(t)[:: args.frame_stride]
        if len(frames) < 10:
            continue
        norms = [np.linalg.norm(D.load_smplx(t, f)["body_pose"]) for f in frames]
        src = frames[int(np.argmin(norms))]
        tg = D.select_target_frames(t, src, pose_distance)
        if len(tg) < 3:
            continue
        rel = os.path.relpath(t.path, args.root).replace(os.sep, "/")
        lines.append(f"{rel} {src} {args.camera} " + " ".join(f"{n}:{f}" for n, f, _ in tg))
        print(lines[-1], "| pose dist:", [round(d, 1) for _, _, d in tg])
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"wrote {len(lines)} samples to {args.out}")


if __name__ == "__main__":
    main()
