#!/usr/bin/env python
"""Build the Track C evaluation split from a CAPE release download.

For each selected sequence:
  * source frame = frame with smallest body-pose norm (closest to neutral standing)
  * 3 target frames with small / medium / large pose difference to the source
Writes one line per sample:
  <subject>/<sequence> <src_frame> front small:<f> medium:<f> large:<f>

Usage:
  python scripts/make_split_cape.py --root /path/to/cape_release --n_takes 25 --out splits/cape_trackC.txt
"""
import argparse
import os
import random
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from animrig.body.rotations import axis_angle_to_matrix  # noqa: E402
from animrig.data import cape as C  # noqa: E402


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
    ap.add_argument("--n_takes", type=int, default=25)
    ap.add_argument("--max_per_subject", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--frame_stride", type=int, default=5, help="subsample frames when searching")
    ap.add_argument("--out", default="splits/cape_trackC.txt")
    args = ap.parse_args()

    takes = C.list_takes(args.root)
    print(f"found {len(takes)} CAPE sequences")
    random.Random(args.seed).shuffle(takes)

    per_subj = {}
    chosen = []
    # round-robin across subjects so every downloaded subject contributes evenly
    remaining = list(takes)
    while remaining and len(chosen) < args.n_takes:
        nxt = []
        picked_round = set()
        for t in remaining:
            cnt = per_subj.get(t.subject, 0)
            if cnt >= args.max_per_subject or t.subject in picked_round:
                if cnt < args.max_per_subject:
                    nxt.append(t)
                continue
            chosen.append(t)
            per_subj[t.subject] = cnt + 1
            picked_round.add(t.subject)
            if len(chosen) >= args.n_takes:
                break
        remaining = nxt

    lines = []
    for t in chosen:
        frames = C.list_frames(t)[:: args.frame_stride]
        if len(frames) < 6:
            continue
        norms = [np.linalg.norm(C.load_smplx(t, f)["body_pose"]) for f in frames]
        src = frames[int(np.argmin(norms))]
        tg = C.select_target_frames(t, src, pose_distance, min_gap=5, stride=args.frame_stride)
        if len(tg) < 3:
            continue
        lines.append(f"{t.subject}/{t.sequence} {src} front " + " ".join(f"{n}:{f}" for n, f, _ in tg))
        print(lines[-1], "| pose dist:", [round(d, 1) for _, _, d in tg])

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"wrote {len(lines)} samples to {args.out}")


if __name__ == "__main__":
    main()
