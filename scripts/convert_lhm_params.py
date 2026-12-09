#!/usr/bin/env python
"""Normalise an SMPL-X parameter file written by another method (LHM, SMPLer-X, ...) to our .npz keys.

  python scripts/convert_lhm_params.py --src path/to/params.{json,npz,npy,pt} --out smplx_params.npz
  python scripts/convert_lhm_params.py --lhm_dir $LHM_DIR --out ...   # newest smplx file under $LHM_DIR/exps
Key aliases are mapped (root_pose->global_orient, lhand_pose->left_hand_pose, trans->transl, ...).
Run with --inspect once to print what the source file contains.
"""
import argparse
import glob
import json
import os

import numpy as np

ALIASES = {
    "global_orient": ["global_orient", "root_pose", "root_orient", "global_pose"],
    "body_pose": ["body_pose", "pose_body"],
    "betas": ["betas", "shape", "shape_param"],
    "transl": ["transl", "trans", "cam_trans", "translation"],
    "left_hand_pose": ["left_hand_pose", "lhand_pose"],
    "right_hand_pose": ["right_hand_pose", "rhand_pose"],
    "jaw_pose": ["jaw_pose"],
    "leye_pose": ["leye_pose"],
    "reye_pose": ["reye_pose"],
    "expression": ["expression", "expr", "expr_param"],
}


def load_any(p):
    if p.endswith(".json"):
        return json.load(open(p))
    if p.endswith(".npz"):
        return dict(np.load(p, allow_pickle=True))
    if p.endswith(".pt") or p.endswith(".pth"):
        import torch

        return {k: v.cpu().numpy() for k, v in torch.load(p, map_location="cpu").items()}
    return np.load(p, allow_pickle=True).item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src")
    ap.add_argument("--lhm_dir")
    ap.add_argument("--out", required=True)
    ap.add_argument("--inspect", action="store_true")
    a = ap.parse_args()
    src = a.src
    if src is None:
        c = [p for ext in ("json", "npz", "npy", "pt") for p in glob.glob(os.path.join(a.lhm_dir, "exps", "**", f"*smplx*.{ext}"), recursive=True)]
        if not c:
            raise SystemExit("no smplx parameter file found under exps/; pass --src")
        src = max(c, key=os.path.getmtime)
    d = load_any(src)
    if a.inspect:
        print(src, {k: np.shape(v) for k, v in d.items()})
    out = {}
    for k, al in ALIASES.items():
        for name in al:
            if name in d:
                out[k] = np.asarray(d[name], np.float32).reshape(1, -1)
                break
    if "global_orient" not in out or "body_pose" not in out:
        raise SystemExit(f"could not find pose keys in {src}: {list(d.keys())}")
    np.savez(a.out, **out)
    print("wrote", a.out, {k: v.shape for k, v in out.items()})


if __name__ == "__main__":
    main()
