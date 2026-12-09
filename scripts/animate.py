#!/usr/bin/env python
"""Animate a single-image reconstruction with an unseen motion (AMASS SMPL-X .npz) -> OBJ sequence.

  python scripts/animate.py --config configs/C4_full.yaml --econ_out $WORK/baselines/econ --name myphoto \
      --motion $DATA_ROOT/AMASS/CMU/01/01_01_stageii.npz --every 4 --out $WORK/anim/myphoto
Open the OBJ sequence in Blender (File > Import > Wavefront, "Import as sequence" add-on) to render a video.
AMASS SMPL-X `poses` is (N,165) = root 3 | body 63 | jaw 3 | eyes 6 | hands 90.
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from animrig.body.model import SMPLXBody  # noqa: E402
from animrig.data.baselines import load_econ, save_mesh  # noqa: E402
from animrig.pipeline import TargetSpec, run_pipeline  # noqa: E402
from animrig.utils.config import load_config  # noqa: E402


def amass_frames(path, every=1, max_frames=300):
    d = np.load(path)
    P = d["poses"][::every][:max_frames]
    out = []
    for p in P:
        out.append({"global_orient": p[None, 0:3] * 0,  # keep our root orientation, animate the body only
                    "body_pose": p[None, 3:66], "jaw_pose": p[None, 66:69],
                    "left_hand_pose": p[None, 75:120], "right_hand_pose": p[None, 120:165]})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--econ_out", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--motion", required=True)
    ap.add_argument("--every", type=int, default=4)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    cfg = load_config(a.config)
    cfg["refine"] = {"enabled": False}  # no GT mask/keypoints here; enable if you cache them
    body = SMPLXBody(cfg["smplx_dir"], device=a.device)
    recon = load_econ(a.econ_out, a.name)
    targets = []
    for i, p in enumerate(amass_frames(a.motion, a.every)):
        q = {k: np.array(v, np.float32) for k, v in recon.smplx.items()}
        q.update({k: np.asarray(v, np.float32) for k, v in p.items() if k != "global_orient"})
        targets.append(TargetSpec(f"{i:04d}", q))
    res = run_pipeline(cfg, body, recon, targets, device=a.device)
    os.makedirs(a.out, exist_ok=True)
    for n, t in res.targets.items():
        save_mesh(os.path.join(a.out, f"frame_{n}.obj"), t["V"], res.faces)
    print(f"wrote {len(res.targets)} frames to {a.out}")


if __name__ == "__main__":
    main()
