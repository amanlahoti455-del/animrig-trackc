#!/usr/bin/env python
"""Create a compact CAPE subset (subsampled frames or split-only frames) for fast Kaggle upload.

Usage:
  python scripts/trim_cape_for_kaggle.py --src ../cape_release --dst ../cape_kaggle --stride 10 --zip
  python scripts/trim_cape_for_kaggle.py --src ../cape_release --dst ../cape_kaggle --split splits/cape_trackC.txt --zip
"""
import argparse
import os
import shutil
import sys
import zipfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from animrig.data import cape as C  # noqa: E402
from animrig.data.split import read_split, take_ref  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--stride", type=int, default=10, help="keep every Nth frame if --split is not given")
    ap.add_argument("--split", default=None, help="if given, keep ONLY source + target frames in this split")
    ap.add_argument("--zip", action="store_true", help="also write <dst>.zip")
    a = ap.parse_args()

    if os.path.exists(a.dst):
        shutil.rmtree(a.dst)
    for folder in ["misc", "seq_lists", "minimal_body_shape"]:
        sp = os.path.join(a.src, folder)
        if os.path.isdir(sp):
            shutil.copytree(sp, os.path.join(a.dst, folder))

    keep_map = None
    if a.split:
        keep_map = {}
        for s in read_split(a.split):
            t = take_ref(a.src, s, dataset="cape")
            keep_map[(t.subject, t.sequence)] = {s.src_frame} | {f for _, f in s.targets}

    n_files = 0
    for t in C.list_takes(a.src):
        fmap = C._frame_map(t)
        if keep_map is not None:
            want = keep_map.get((t.subject, t.sequence))
            if not want:
                continue
            frames = [f for f in sorted(fmap) if f in want]
        else:
            frames = sorted(fmap)[:: a.stride]
        out_dir = os.path.join(a.dst, "sequences", t.subject, t.sequence)
        os.makedirs(out_dir, exist_ok=True)
        for f in frames:
            shutil.copy2(fmap[f], os.path.join(out_dir, os.path.basename(fmap[f])))
            n_files += 1
    print(f"copied {n_files} .npz frames to {a.dst}")

    if a.zip:
        zpath = a.dst.rstrip("/\\") + ".zip"
        with zipfile.ZipFile(zpath, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for root, _, files in os.walk(a.dst):
                for fn in files:
                    fp = os.path.join(root, fn)
                    zf.write(fp, os.path.relpath(fp, a.dst))
        mb = os.path.getsize(zpath) / (1024 * 1024)
        print(f"wrote {zpath} ({mb:.1f} MB)")


if __name__ == "__main__":
    main()
