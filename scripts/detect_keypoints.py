#!/usr/bin/env python
"""Cache 2D keypoints (COCO-17, ViTPose) for every prepared input image.

  python scripts/detect_keypoints.py --inputs work/inputs --out work/keypoints
Writes <out>/<sample id>.npy  (17,3) = (u, v, confidence).
"""
import argparse
import glob
import os
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from animrig.fit.keypoints import ViTPoseDetector  # noqa: E402
from animrig.fit.masks import load_mask, mask_rembg  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="usyd-community/vitpose-base-simple")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    det = ViTPoseDetector(a.model)
    for p in sorted(glob.glob(os.path.join(a.inputs, "images", "*.png"))):
        sid = os.path.splitext(os.path.basename(p))[0]
        dst = os.path.join(a.out, sid + ".npy")
        if os.path.exists(dst):
            continue
        img = np.asarray(Image.open(p).convert("RGB"))
        mp = os.path.join(a.inputs, "masks", sid + ".png")
        mask = load_mask(mp) if os.path.exists(mp) else mask_rembg(img)
        np.save(dst, det(img, mask))
        print(sid)


if __name__ == "__main__":
    main()
