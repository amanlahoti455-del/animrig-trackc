"""4D-Dress loader (https://github.com/eth-ait/4d-dress).

Expected layout (from the official README):
    <root>/<subject 00xxx>/<Inner|Outer>/<Take*>/
        basic_info.pkl
        Meshes_pkl/mesh-f{frame:05d}.pkl      (vertices, faces, colors, normals, uvs)
        Meshes_pkl/atlas-f{frame:05d}.pkl     (UV texture)
        SMPL/,  SMPLX/mesh-f{frame:05d}_smplx.pkl / .ply
        Semantic/labels/label-f{frame:05d}.pkl   (per-vertex labels)
        Capture/cameras.pkl, Capture/<cam>/images/capture-f{frame:05d}.png, masks/mask-f{frame:05d}.png

Surface labels: 0 skin, 1 hair, 2 shoe, 3 upper, 4 lower, 5 outer.
Cameras: 0004, 0028, 0052, 0076. cameras.pkl is in the PyTorch3D convention.

The exact key names inside the pickles are read defensively (several aliases),
and `inspect_take()` prints what a take actually contains, so the loader can
be adjusted in one place once the data is downloaded.
"""
from __future__ import annotations

import glob
import os
import pickle
from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np

SURFACE_LABELS = ["skin", "hair", "shoe", "upper", "lower", "outer"]
CAMERAS = ["0004", "0028", "0052", "0076"]

_ALIASES = {
    "vertices": ["vertices", "verts", "v"],
    "faces": ["faces", "f", "triangles"],
    "colors": ["colors", "vertex_colors", "colours"],
    "normals": ["normals", "vertex_normals"],
    "labels": ["scan_labels", "labels", "label", "vertex_labels"],
}
_SMPLX_ALIASES = {
    "global_orient": ["global_orient", "root_orient", "global_pose"],
    "body_pose": ["body_pose", "pose_body"],
    "betas": ["betas", "shape"],
    "transl": ["transl", "trans", "translation"],
    "left_hand_pose": ["left_hand_pose", "lhand_pose"],
    "right_hand_pose": ["right_hand_pose", "rhand_pose"],
    "jaw_pose": ["jaw_pose"],
    "leye_pose": ["leye_pose"],
    "reye_pose": ["reye_pose"],
    "expression": ["expression", "expr"],
}


def load_pickle(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def _get(d: dict, key: str, aliases=_ALIASES):
    for k in aliases.get(key, [key]):
        if k in d:
            return d[k]
    return None


@dataclass
class Frame:
    vertices: np.ndarray
    faces: np.ndarray
    colors: Optional[np.ndarray]
    labels: Optional[np.ndarray]
    smplx: Dict[str, np.ndarray]


@dataclass
class TakeRef:
    root: str
    subject: str
    outfit: str
    take: str

    @property
    def path(self):
        return os.path.join(self.root, self.subject, self.outfit, self.take)

    @property
    def id(self):
        return f"{self.subject}_{self.outfit}_{self.take}"


def list_takes(root: str):
    out = []
    for p in sorted(glob.glob(os.path.join(root, "*", "*", "Take*"))):
        subj, outfit, take = p.split(os.sep)[-3:]
        out.append(TakeRef(root, subj, outfit, take))
    return out


def list_frames(take: TakeRef):
    files = sorted(glob.glob(os.path.join(take.path, "Meshes_pkl", "mesh-f*.pkl")))
    return [int(os.path.basename(f)[6:11]) for f in files]


def load_smplx(take: TakeRef, frame: int) -> Dict[str, np.ndarray]:
    cands = glob.glob(os.path.join(take.path, "SMPLX", f"mesh-f{frame:05d}_smplx.pkl")) + \
        glob.glob(os.path.join(take.path, "SMPLX", f"*f{frame:05d}*.pkl"))
    if not cands:
        raise FileNotFoundError(f"no SMPL-X pkl for {take.id} frame {frame}")
    raw = load_pickle(cands[0])
    out = {}
    for k in _SMPLX_ALIASES:
        v = _get(raw, k, _SMPLX_ALIASES)
        if v is not None:
            out[k] = np.asarray(v, np.float32).reshape(1, -1)
    return out


def load_frame(take: TakeRef, frame: int, with_labels: bool = True) -> Frame:
    m = load_pickle(os.path.join(take.path, "Meshes_pkl", f"mesh-f{frame:05d}.pkl"))
    labels = None
    if with_labels:
        lp = os.path.join(take.path, "Semantic", "labels", f"label-f{frame:05d}.pkl")
        if os.path.exists(lp):
            ld = load_pickle(lp)
            labels = np.asarray(_get(ld, "labels") if isinstance(ld, dict) else ld).ravel()
    colors = _get(m, "colors")
    return Frame(np.asarray(_get(m, "vertices"), np.float64), np.asarray(_get(m, "faces"), np.int64),
                 None if colors is None else np.asarray(colors), labels, load_smplx(take, frame))


def load_cameras(take: TakeRef) -> dict:
    return load_pickle(os.path.join(take.path, "Capture", "cameras.pkl"))


def image_path(take: TakeRef, frame: int, cam: str = "0004") -> str:
    return os.path.join(take.path, "Capture", cam, "images", f"capture-f{frame:05d}.png")


def mask_path(take: TakeRef, frame: int, cam: str = "0004") -> str:
    return os.path.join(take.path, "Capture", cam, "masks", f"mask-f{frame:05d}.png")


def inspect_take(take: TakeRef, frame: Optional[int] = None):
    """Print the structure of one take (run once after download to check key names)."""
    frames = list_frames(take)
    frame = frames[0] if frame is None else frame
    print("take:", take.path, "| frames:", len(frames), "| first:", frames[:3])
    m = load_pickle(os.path.join(take.path, "Meshes_pkl", f"mesh-f{frame:05d}.pkl"))
    print("mesh keys:", {k: getattr(v, "shape", type(v)) for k, v in m.items()})
    for sub in ["SMPLX", "SMPL"]:
        c = sorted(glob.glob(os.path.join(take.path, sub, f"*f{frame:05d}*.pkl")))
        if c:
            d = load_pickle(c[0])
            print(sub, os.path.basename(c[0]), {k: np.shape(v) for k, v in d.items()})
    lp = os.path.join(take.path, "Semantic", "labels", f"label-f{frame:05d}.pkl")
    if os.path.exists(lp):
        d = load_pickle(lp)
        print("label keys:", {k: np.shape(v) for k, v in d.items()} if isinstance(d, dict) else np.shape(d))
    cp = os.path.join(take.path, "Capture", "cameras.pkl")
    if os.path.exists(cp):
        c = load_pickle(cp)
        print("cameras:", {k: (list(v.keys()) if isinstance(v, dict) else np.shape(v)) for k, v in c.items()})


def select_target_frames(take: TakeRef, src_frame: int, pose_dist_fn, n_bins: int = 3, min_gap: int = 10):
    """Pick target frames with small / medium / large pose difference to the source.

    pose_dist_fn(smplx_a, smplx_b) -> float (e.g. mean joint-angle difference).
    Returns a list of (bin_name, frame).
    """
    frames = [f for f in list_frames(take) if abs(f - src_frame) >= min_gap]
    if not frames:
        return []
    src = load_smplx(take, src_frame)
    d = np.array([pose_dist_fn(src, load_smplx(take, f)) for f in frames])
    order = np.argsort(d)
    names = ["small", "medium", "large"][:n_bins] if n_bins <= 3 else [f"bin{i}" for i in range(n_bins)]
    qs = np.linspace(0.15, 0.95, n_bins)
    return [(names[i], int(frames[order[int(q * (len(order) - 1))]]), float(d[order[int(q * (len(order) - 1))]]))
            for i, q in enumerate(qs)]
