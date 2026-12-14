"""CAPE dataset loader and headless frontal renderer (https://cape.is.tue.mpg.de).

Expected layout (from `cape_release.zip` + downloaded per-subject zips):
    <root>/
        misc/smpl_tris.npy             (13776, 3) SMPL faces
        misc/subj_genders.pkl          dict {subject_id: 'male' | 'female'}
        sequences/<subject>/<sequence>/<sequence>.<frame:06d>.npz
            keys: transl (3,), v_cano (6890,3), pose (72,), v_posed (6890,3)

Each subject zip unzipped into `<root>/sequences/` places `<subject>/<sequence>/*.npz` there.
We map CAPE's SMPL `pose` (72,) -> SMPL-X `global_orient` (1,3) + `body_pose` (1,63) and `transl` (1,3).
"""
from __future__ import annotations

import glob
import os
import pickle
import re
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np

from ..geometry.mesh_ops import vertex_normals

_FRAME_RE = re.compile(r"\.(\d+)\.npz$")


def _find_first(root: str, *rel_candidates: str) -> str:
    for rel in rel_candidates:
        p = os.path.join(root, rel)
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f"None of {rel_candidates} found under {root}")


def load_smpl_tris(root: str) -> np.ndarray:
    p = _find_first(root, os.path.join("misc", "smpl_tris.npy"), "smpl_tris.npy")
    return np.load(p).astype(np.int64)


def load_genders(root: str) -> Dict[str, str]:
    try:
        p = _find_first(root, os.path.join("misc", "subj_genders.pkl"), "subj_genders.pkl")
        with open(p, "rb") as f:
            return {str(k): str(v).lower() for k, v in pickle.load(f).items()}
    except FileNotFoundError:
        return {}


@dataclass
class CapeTakeRef:
    root: str
    subject: str
    sequence: str

    @property
    def path(self) -> str:
        seq_dir = os.path.join(self.root, "sequences", self.subject, self.sequence)
        if os.path.isdir(seq_dir):
            return seq_dir
        return os.path.join(self.root, self.subject, self.sequence)

    @property
    def id(self) -> str:
        return f"{self.subject}_{self.sequence}"


@dataclass
class CapeFrame:
    vertices: np.ndarray
    faces: np.ndarray
    colors: Optional[np.ndarray]
    labels: Optional[np.ndarray]
    smplx: Dict[str, np.ndarray]


def list_takes(root: str):
    seq_root = os.path.join(root, "sequences")
    base = seq_root if os.path.isdir(seq_root) else root
    out = []
    if not os.path.isdir(base):
        return out
    for subj in sorted(os.listdir(base)):
        sp = os.path.join(base, subj)
        if not os.path.isdir(sp) or subj in ("misc", "minimal_body_shape", "overview_imgs", "seq_lists"):
            continue
        for seq in sorted(os.listdir(sp)):
            qp = os.path.join(sp, seq)
            if os.path.isdir(qp) and glob.glob(os.path.join(qp, "*.npz")):
                out.append(CapeTakeRef(root, subj, seq))
    return out


def _frame_map(take: CapeTakeRef) -> Dict[int, str]:
    out = {}
    for p in sorted(glob.glob(os.path.join(take.path, "*.npz"))):
        m = _FRAME_RE.search(os.path.basename(p))
        if m:
            out[int(m.group(1))] = p
    return out


def list_frames(take: CapeTakeRef):
    return sorted(_frame_map(take).keys())


def _frame_path(take: CapeTakeRef, frame: int) -> str:
    fmap = _frame_map(take)
    if frame not in fmap:
        raise FileNotFoundError(f"no frame {frame} in {take.path}")
    return fmap[frame]


def load_smplx(take: CapeTakeRef, frame: int) -> Dict[str, np.ndarray]:
    d = np.load(_frame_path(take, frame), allow_pickle=True)
    pose = np.asarray(d["pose"], np.float32).reshape(-1)
    transl = np.asarray(d["transl"], np.float32).reshape(1, 3)
    return {
        "global_orient": pose[:3].reshape(1, 3),
        "body_pose": pose[3:66].reshape(1, 63),
        "transl": transl,
    }


def load_frame(take: CapeTakeRef, frame: int, tris: Optional[np.ndarray] = None,
               with_labels: bool = False) -> CapeFrame:
    d = np.load(_frame_path(take, frame), allow_pickle=True)
    faces = load_smpl_tris(take.root) if tris is None else tris
    pose = np.asarray(d["pose"], np.float32).reshape(-1)
    transl = np.asarray(d["transl"], np.float32).reshape(1, 3)
    smplx = {
        "global_orient": pose[:3].reshape(1, 3),
        "body_pose": pose[3:66].reshape(1, 63),
        "transl": transl,
    }
    return CapeFrame(np.asarray(d["v_posed"], np.float64), faces, None, None, smplx)


def subject_gender(root: str, subject: str, genders: Optional[Dict[str, str]] = None) -> str:
    gmap = load_genders(root) if genders is None else genders
    g = gmap.get(subject, "neutral")
    return g if g in ("male", "female", "neutral") else "neutral"


def inspect_take(take: CapeTakeRef, frame: Optional[int] = None):
    frames = list_frames(take)
    frame = frames[0] if frame is None else frame
    d = np.load(_frame_path(take, frame), allow_pickle=True)
    g = subject_gender(take.root, take.subject)
    print(f"take: {take.path} | gender: {g} | frames: {len(frames)} | first: {frames[:3]}")
    print("npz keys:", {k: (d[k].shape, str(d[k].dtype)) for k in d.files})


def select_target_frames(take: CapeTakeRef, src_frame: int, pose_dist_fn, n_bins: int = 3,
                         min_gap: int = 10, stride: int = 1):
    frames = [f for f in list_frames(take)[::stride] if abs(f - src_frame) >= min_gap]
    if not frames:
        return []
    src = load_smplx(take, src_frame)
    d = np.array([pose_dist_fn(src, load_smplx(take, f)) for f in frames])
    order = np.argsort(d)
    names = ["small", "medium", "large"][:n_bins] if n_bins <= 3 else [f"bin{i}" for i in range(n_bins)]
    qs = np.linspace(0.15, 0.95, n_bins)
    return [(names[i], int(frames[order[int(q * (len(order) - 1))]]), float(d[order[int(q * (len(order) - 1))]]))
            for i, q in enumerate(qs)]


def render_frontal(V: np.ndarray, F: np.ndarray, size: int = 768,
                   pad: float = 0.12, yaw_deg: float = 0.0) -> Tuple[np.ndarray, np.ndarray]:
    """Headless orthographic Z-buffer renderer (no OpenGL/EGL needed).

    Assumes Y-up, character facing +Z (standard SMPL/CAPE convention).
    `yaw_deg` rotates around +Y before projecting for multi-view qualitative strips.
    Returns (rgb uint8 (size,size,3) on white bg, mask uint8 (size,size) in {0,255}).
    """
    V = np.asarray(V, np.float64)
    F = np.asarray(F, np.int64)
    if yaw_deg != 0.0:
        a = np.deg2rad(yaw_deg)
        c, s = np.cos(a), np.sin(a)
        R = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)
        center = V.mean(0, keepdims=True)
        V = (V - center) @ R.T + center
    vn = vertex_normals(V, F)

    xmin, xmax = V[:, 0].min(), V[:, 0].max()
    ymin, ymax = V[:, 1].min(), V[:, 1].max()
    span = max(xmax - xmin, ymax - ymin, 1e-6)
    scale = size * (1.0 - 2.0 * pad) / span
    cx, cy = 0.5 * (xmin + xmax), 0.5 * (ymin + ymax)

    u = (V[:, 0] - cx) * scale + 0.5 * size
    v = -(V[:, 1] - cy) * scale + 0.5 * size
    z = V[:, 2]

    # Backface culling in screen space (after Y flip, front faces have positive signed area or z-normal > 0)
    fn_z = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])[:, 2]
    keep = fn_z > 0
    Fk = F[keep]

    # Two-light soft studio shading on neutral clay tone
    l1 = np.array([0.3, 0.5, 0.8]); l1 /= np.linalg.norm(l1)
    l2 = np.array([-0.4, 0.1, 0.7]); l2 /= np.linalg.norm(l2)
    inten = 0.30 + 0.55 * np.clip(vn @ l1, 0.0, 1.0) + 0.25 * np.clip(vn @ l2, 0.0, 1.0)
    inten = np.clip(inten, 0.0, 1.0)
    base = np.array([0.78, 0.75, 0.73], np.float64)
    v_col = np.clip(inten[:, None] * base[None, :], 0.0, 1.0)

    rgb = np.ones((size, size, 3), dtype=np.float64)
    zbuf = np.full((size, size), -np.inf, dtype=np.float64)
    mask = np.zeros((size, size), dtype=np.uint8)

    pts2 = np.stack([u, v], axis=1)
    for tri in Fk:
        i0, i1, i2 = tri
        x0, y0 = pts2[i0]
        x1, y1 = pts2[i1]
        x2, y2 = pts2[i2]
        area = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0)
        if abs(area) < 1e-6:
            continue
        bx0 = max(0, int(np.floor(min(x0, x1, x2))))
        bx1 = min(size - 1, int(np.ceil(max(x0, x1, x2))))
        by0 = max(0, int(np.floor(min(y0, y1, y2))))
        by1 = min(size - 1, int(np.ceil(max(y0, y1, y2))))
        if bx0 > bx1 or by0 > by1:
            continue
        xs = np.arange(bx0, bx1 + 1, dtype=np.float64) + 0.5
        ys = np.arange(by0, by1 + 1, dtype=np.float64) + 0.5
        gx, gy = np.meshgrid(xs, ys)
        w0 = ((x1 - gx) * (y2 - gy) - (y1 - gy) * (x2 - gx)) / area
        w1 = ((x2 - gx) * (y0 - gy) - (y2 - gy) * (x0 - gx)) / area
        w2 = 1.0 - w0 - w1
        inside = (w0 >= -2e-3) & (w1 >= -2e-3) & (w2 >= -2e-3)
        if not inside.any():
            continue
        zp = w0 * z[i0] + w1 * z[i1] + w2 * z[i2]
        sub_z = zbuf[by0:by1 + 1, bx0:bx1 + 1]
        hit = inside & (zp > sub_z)
        if not hit.any():
            continue
        sub_z[hit] = zp[hit]
        c_tri = (w0[..., None] * v_col[i0] + w1[..., None] * v_col[i1] + w2[..., None] * v_col[i2])
        rgb[by0:by1 + 1, bx0:bx1 + 1][hit] = c_tri[hit]
        mask[by0:by1 + 1, bx0:bx1 + 1][hit] = 255

    return (np.clip(rgb, 0.0, 1.0) * 255.0).astype(np.uint8), mask
