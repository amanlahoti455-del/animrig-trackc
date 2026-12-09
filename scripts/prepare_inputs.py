#!/usr/bin/env python
"""Copy the source images of a split into one folder, named by sample id, as input
for the baselines (ECON `-in_dir`, LHM image folder). Also copies the dataset masks.

  python scripts/prepare_inputs.py --root /data/4D-DRESS --split splits/4ddress_trackC.txt --out work/inputs
"""
import argparse
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from animrig.data import fourddress as D  # noqa: E402
from animrig.data.split import read_split, take_ref  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--white_bg", action="store_true", help="composite onto white using the dataset mask")
    a = ap.parse_args()
    os.makedirs(os.path.join(a.out, "images"), exist_ok=True)
    os.makedirs(os.path.join(a.out, "masks"), exist_ok=True)
    for s in read_split(a.split):
        t = take_ref(a.root, s)
        src_img = D.image_path(t, s.src_frame, s.camera)
        src_msk = D.mask_path(t, s.src_frame, s.camera)
        dst = os.path.join(a.out, "images", s.id + ".png")
        if a.white_bg and os.path.exists(src_msk):
            import numpy as np
            from PIL import Image

            im = np.asarray(Image.open(src_img).convert("RGB")).astype(float)
            m = (np.asarray(Image.open(src_msk).convert("L")) > 127)[..., None]
            Image.fromarray((im * m + 255 * (1 - m)).astype("uint8")).save(dst)
        else:
            shutil.copy(src_img, dst)
        if os.path.exists(src_msk):
            shutil.copy(src_msk, os.path.join(a.out, "masks", s.id + ".png"))
        print(s.id)


if __name__ == "__main__":
    main()
