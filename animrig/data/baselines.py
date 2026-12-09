"""Readers for the outputs of the Stage-1 baselines.

ECON (github.com/YuliangXiu/ECON), after `python -m apps.infer -cfg ./configs/econ.yaml -in_dir ... -out_dir ...`:
    <out>/econ/obj/<name>_0_full.obj      clothed mesh (the reconstruction we re-pose)
    <out>/econ/obj/<name>_smpl_00.npy     dict of SMPL-X params (+ 'scale', 'transl')
    <out>/econ/obj/<name>_smpl_00.obj     fitted SMPL-X body mesh
ECON's params are in its own normalised camera space; the body mesh written
next to them is the reference we bind to (we re-run SMPL-X with the params and
check it matches that mesh, see `check_body_consistency`).

LHM (github.com/aigc3d/LHM): `inference_mesh.sh` exports a mesh; the SMPL-X
params it estimated are saved by the pipeline (path set in configs/*.yaml).
"""
from __future__ import annotations

import glob
import os
from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np


@dataclass
class Reconstruction:
    name: str
    vertices: np.ndarray
    faces: np.ndarray
    colors: Optional[np.ndarray]
    smplx: Dict[str, np.ndarray]       # body parameters in the reconstruction's frame
    body_vertices: Optional[np.ndarray] = None
    body_faces: Optional[np.ndarray] = None


def load_mesh(path: str):
    import trimesh

    m = trimesh.load(path, process=False, force="mesh")
    colors = None
    if hasattr(m.visual, "vertex_colors") and m.visual.kind == "vertex":
        colors = np.asarray(m.visual.vertex_colors)[:, :3]
    return np.asarray(m.vertices, np.float64), np.asarray(m.faces, np.int64), colors


def save_mesh(path: str, V: np.ndarray, F: np.ndarray, colors: Optional[np.ndarray] = None):
    import trimesh

    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    trimesh.Trimesh(V, F, vertex_colors=colors, process=False).export(path)


def _to_axis_angle(x: np.ndarray) -> np.ndarray:
    """ECON may store rotations as matrices (...,3,3) or 6D; convert to axis-angle (1,K*3)."""
    import torch

    from ..body.rotations import matrix_to_axis_angle, rot6d_to_matrix

    x = np.asarray(x, np.float32)
    if x.shape[-2:] == (3, 3):
        aa = matrix_to_axis_angle(torch.from_numpy(x)).numpy()
    elif x.shape[-1] == 6:
        aa = matrix_to_axis_angle(rot6d_to_matrix(torch.from_numpy(x))).numpy()
    else:
        aa = x
    return aa.reshape(1, -1)


POSE_PARAMS = {"global_orient", "body_pose", "jaw_pose", "leye_pose", "reye_pose", "left_hand_pose", "right_hand_pose"}


def load_econ(out_dir: str, name: str) -> Reconstruction:
    obj_dir = os.path.join(out_dir, "econ", "obj")
    V, F, C = load_mesh(os.path.join(obj_dir, f"{name}_0_full.obj"))
    raw = np.load(os.path.join(obj_dir, f"{name}_smpl_00.npy"), allow_pickle=True).item()
    params = {}
    for k, v in raw.items():
        v = v.detach().cpu().numpy() if hasattr(v, "detach") else np.asarray(v)
        params[k] = _to_axis_angle(v) if k in POSE_PARAMS else np.asarray(v, np.float32).reshape(1, -1)
    bV = bF = None
    bp = os.path.join(obj_dir, f"{name}_smpl_00.obj")
    if os.path.exists(bp):
        bV, bF, _ = load_mesh(bp)
    return Reconstruction(name, V, F, C, params, bV, bF)


def load_generic(mesh_path: str, smplx_npz: str, name: Optional[str] = None) -> Reconstruction:
    """Any method that writes a mesh + an .npz/.npy/.pkl of SMPL-X parameters (e.g. LHM)."""
    V, F, C = load_mesh(mesh_path)
    if smplx_npz.endswith(".npz"):
        raw = dict(np.load(smplx_npz, allow_pickle=True))
    elif smplx_npz.endswith(".pkl"):
        import pickle

        raw = pickle.load(open(smplx_npz, "rb"))
    else:
        raw = np.load(smplx_npz, allow_pickle=True).item()
    params = {k: (_to_axis_angle(v) if k in POSE_PARAMS else np.asarray(v, np.float32).reshape(1, -1))
              for k, v in raw.items() if np.asarray(v).dtype != object}
    return Reconstruction(name or os.path.splitext(os.path.basename(mesh_path))[0], V, F, C, params)


def find_econ_names(out_dir: str):
    return sorted(os.path.basename(p)[: -len("_0_full.obj")]
                  for p in glob.glob(os.path.join(out_dir, "econ", "obj", "*_0_full.obj")))


def check_body_consistency(body_V_from_params: np.ndarray, body_V_saved: Optional[np.ndarray]) -> Optional[float]:
    """Mean vertex distance between the SMPL-X we rebuild and the body mesh the baseline saved."""
    if body_V_saved is None or body_V_saved.shape != body_V_from_params.shape:
        return None
    return float(np.linalg.norm(body_V_from_params - body_V_saved, axis=1).mean())
