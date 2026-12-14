#!/usr/bin/env python
"""Render frontal RGB images and silhouette masks from CAPE source frames for baselines (ECON / LHM).

  python scripts/prepare_inputs_cape.py --root /path/to/cape_release --split splits/cape_trackC.txt --out work/inputs
Writes:
  <out>/images/<sample id>.png
  <out>/masks/<sample id>.png
"""
import argparse
import os
import sys

from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from animrig.data import cape as C  # noqa: E402
from animrig.data.split import read_split, take_ref  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--size", type=int, default=768)
    a = ap.parse_args()

    os.makedirs(os.path.join(a.out, "images"), exist_ok=True)
    os.makedirs(os.path.join(a.out, "masks"), exist_ok=True)
    tris = C.load_smpl_tris(a.root)
    for s in read_split(a.split):
        img_p = os.path.join(a.out, "images", s.id + ".png")
        msk_p = os.path.join(a.out, "masks", s.id + ".png")
        if os.path.exists(img_p) and os.path.exists(msk_p):
            continue
        t = take_ref(a.root, s, dataset="cape")
        fr = C.load_frame(t, s.src_frame, tris=tris)
        rgb, mask = C.render_frontal(fr.vertices, fr.faces, size=a.size)
        Image.fromarray(rgb).save(img_p)
        Image.fromarray(mask).save(msk_p)
        print(s.id)


if __name__ == "__main__":
    main()
