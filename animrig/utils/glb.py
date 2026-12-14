"""Export an animation-ready clothed mesh as a glTF 2.0 binary (.glb) asset.

Packs canonical unposed mesh geometry, normals, SMPL-X (or ToyBody) skeleton
hierarchy, column-major inverse bind matrices, top-4 normalised LBS skin weights
(`JOINTS_0`, `WEIGHTS_0`), and optional keyframe skeletal animation channels.

Note: standard glTF 2.0 uses linear blend skinning with at most 4 joint influences
per vertex and does not evaluate SMPL-X pose-corrective blendshapes natively.
"""
from __future__ import annotations

import json
import os
import struct
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from ..body.model import SMPLX_JOINTS, full_pose, to_tensor_params
from ..body.rotations import axis_angle_to_matrix, matrix_to_quaternion
from ..geometry.mesh_ops import vertex_normals
from ..skinning.skinning import unpose

_COMP_USHORT = 5123
_COMP_UINT = 5125
_COMP_FLOAT = 5126
_TARGET_ARRAY = 34962
_TARGET_ELEMENT = 34963


def top_k_skinning_weights(W: np.ndarray, k: int = 4) -> Tuple[np.ndarray, np.ndarray, float]:
    """Truncate dense (N, J) skinning weights to top-k joints per vertex and re-normalise.

    Returns (joints_k uint16 (N, k), weights_k float32 (N, k), mean_retained_mass float).
    """
    W = np.maximum(np.asarray(W, dtype=np.float64), 0.0)
    n_verts, n_joints = W.shape
    kk = min(k, n_joints)
    idx = np.argpartition(-W, kk - 1, axis=1)[:, :kk]
    vals = np.take_along_axis(W, idx, axis=1)
    order = np.argsort(-vals, axis=1)
    idx = np.take_along_axis(idx, order, axis=1)
    vals = np.take_along_axis(vals, order, axis=1)

    total = np.maximum(W.sum(axis=1), 1e-8)
    retained = float(np.mean(vals.sum(axis=1) / total))

    if kk < k:
        pad_n = k - kk
        idx = np.pad(idx, ((0, 0), (0, pad_n)), constant_values=0)
        vals = np.pad(vals, ((0, 0), (0, pad_n)), constant_values=0.0)

    row_sum = vals.sum(axis=1, keepdims=True)
    bad = row_sum[:, 0] < 1e-8
    vals = vals / np.maximum(row_sum, 1e-8)
    if bad.any():
        vals[bad] = 0.0
        vals[bad, 0] = 1.0
        idx[bad, 0] = 0
    return idx.astype(np.uint16), vals.astype(np.float32), retained


def _joint_names(n_joints: int) -> List[str]:
    inv = {idx: name for name, idx in SMPLX_JOINTS.items()}
    return [inv.get(j, f"joint_{j:02d}") for j in range(n_joints)]


def _pose_dicts_to_joint_quats_xyzw(pose_frames: Sequence[Dict], n_joints: int, parents: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Convert SMPL-X / ToyBody pose dicts into (T, J, 4) xyzw quaternions and (T, 3) root delta transl."""
    quats = []
    transls = []
    for pf in pose_frames:
        pt = to_tensor_params(pf, device="cpu", dtype=torch.float32)
        aa = full_pose(pt).reshape(-1, 3)
        j_use = min(aa.shape[0], n_joints)
        R = axis_angle_to_matrix(aa[:j_use])
        q_wxyz = matrix_to_quaternion(R).cpu().numpy()
        q_xyzw = np.zeros((n_joints, 4), dtype=np.float32)
        q_xyzw[:, 3] = 1.0
        q_xyzw[:j_use] = q_wxyz[:, [1, 2, 3, 0]].astype(np.float32)
        quats.append(q_xyzw)
        transls.append(pt["transl"][0].cpu().numpy().astype(np.float32))
    return np.stack(quats, axis=0), np.stack(transls, axis=0)


def build_glb_bytes(
    V_rest: np.ndarray,
    F: np.ndarray,
    J_rest: np.ndarray,
    parents: np.ndarray,
    W: np.ndarray,
    joint_names: Optional[List[str]] = None,
    pose_frames: Optional[Sequence[Dict]] = None,
    fps: float = 12.0,
    colors: Optional[np.ndarray] = None,
    mesh_name: str = "clothed_human",
    clip_name: str = "animrig_motion",
) -> Tuple[bytes, dict]:
    """Pack geometry, skeleton hierarchy, IBMs, skin weights, and optional clip into GLB bytes."""
    V = np.asarray(V_rest, dtype=np.float32)
    F_u32 = np.asarray(F, dtype=np.uint32).reshape(-1)
    J = np.asarray(J_rest, dtype=np.float32)
    parents_i = np.asarray(parents, dtype=np.int64)
    n_joints = J.shape[0]
    names = joint_names or _joint_names(n_joints)

    normals = vertex_normals(V.astype(np.float64), np.asarray(F, dtype=np.int64)).astype(np.float32)
    joints4, weights4, retained = top_k_skinning_weights(W, k=4)

    # Inverse bind matrices: G_rest[j] = translate(J[j]) -> IBM[j] = translate(-J[j]), column-major for glTF.
    ibms = np.repeat(np.eye(4, dtype=np.float32)[None], n_joints, axis=0)
    ibms[:, :3, 3] = -J
    ibms_col_major = np.ascontiguousarray(ibms.transpose(0, 2, 1), dtype=np.float32)

    buf = bytearray()
    buffer_views = []
    accessors = []

    def add_view(arr: np.ndarray, target: Optional[int] = None) -> int:
        raw = np.ascontiguousarray(arr).tobytes()
        while len(buf) % 4 != 0:
            buf.append(0)
        offset = len(buf)
        buf.extend(raw)
        bv = {"buffer": 0, "byteOffset": offset, "byteLength": len(raw)}
        if target is not None:
            bv["target"] = target
        buffer_views.append(bv)
        return len(buffer_views) - 1

    def add_accessor(bv_idx: int, comp_type: int, count: int, acc_type: str,
                     vmin: Optional[List[float]] = None, vmax: Optional[List[float]] = None) -> int:
        acc = {"bufferView": bv_idx, "componentType": comp_type, "count": int(count), "type": acc_type}
        if vmin is not None and vmax is not None:
            acc["min"] = vmin
            acc["max"] = vmax
        accessors.append(acc)
        return len(accessors) - 1

    bv_idx = add_view(F_u32, _TARGET_ELEMENT)
    acc_idx = add_accessor(bv_idx, _COMP_UINT, len(F_u32), "SCALAR")

    bv_pos = add_view(V, _TARGET_ARRAY)
    acc_pos = add_accessor(bv_pos, _COMP_FLOAT, len(V), "VEC3", V.min(0).tolist(), V.max(0).tolist())

    bv_nrm = add_view(normals, _TARGET_ARRAY)
    acc_nrm = add_accessor(bv_nrm, _COMP_FLOAT, len(normals), "VEC3")

    bv_jnt = add_view(joints4, _TARGET_ARRAY)
    acc_jnt = add_accessor(bv_jnt, _COMP_USHORT, len(joints4), "VEC4")

    bv_wgt = add_view(weights4, _TARGET_ARRAY)
    acc_wgt = add_accessor(bv_wgt, _COMP_FLOAT, len(weights4), "VEC4")

    attributes = {"POSITION": acc_pos, "NORMAL": acc_nrm, "JOINTS_0": acc_jnt, "WEIGHTS_0": acc_wgt}
    if colors is not None and len(colors) == len(V):
        col = np.asarray(colors, dtype=np.float32)
        if col.max() > 1.0:
            col = col / 255.0
        col = np.clip(col[:, :3], 0.0, 1.0)
        bv_col = add_view(col, _TARGET_ARRAY)
        attributes["COLOR_0"] = add_accessor(bv_col, _COMP_FLOAT, len(col), "VEC3")

    bv_ibm = add_view(ibms_col_major, None)
    acc_ibm = add_accessor(bv_ibm, _COMP_FLOAT, n_joints, "MAT4")

    # Nodes: 0 = skinned mesh, 1..n_joints = bone hierarchy matching parents
    children_map = {j: [] for j in range(n_joints)}
    roots = []
    for j in range(n_joints):
        pj = int(parents_i[j])
        if pj < 0 or pj >= n_joints or pj == j:
            roots.append(j)
        else:
            children_map[pj].append(j)

    nodes = [{"name": mesh_name, "mesh": 0, "skin": 0}]
    for j in range(n_joints):
        pj = int(parents_i[j])
        loc = J[j] if pj < 0 or pj >= n_joints or pj == j else (J[j] - J[pj])
        nd = {
            "name": names[j],
            "translation": [float(loc[0]), float(loc[1]), float(loc[2])],
            "rotation": [0.0, 0.0, 0.0, 1.0],
        }
        if children_map[j]:
            nd["children"] = [1 + c for c in children_map[j]]
        nodes.append(nd)

    root_joint_idx = roots[0] if roots else 0
    scene_nodes = [0] + [1 + r for r in (roots or [0])]

    gltf = {
        "asset": {"version": "2.0", "generator": "animrig.utils.glb"},
        "scene": 0,
        "scenes": [{"nodes": scene_nodes}],
        "nodes": nodes,
        "meshes": [{
            "name": mesh_name,
            "primitives": [{"attributes": attributes, "indices": acc_idx, "material": 0}],
        }],
        "materials": [{
            "name": "garment_clay",
            "pbrMetallicRoughness": {"baseColorFactor": [0.78, 0.75, 0.73, 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.85},
            "doubleSided": True,
        }],
        "skins": [{
            "name": "smplx_skin",
            "inverseBindMatrices": acc_ibm,
            "skeleton": 1 + root_joint_idx,
            "joints": [1 + j for j in range(n_joints)],
        }],
    }

    if pose_frames:
        n_frames = len(pose_frames)
        times = (np.arange(n_frames, dtype=np.float32) / float(max(fps, 1e-3))).astype(np.float32)
        bv_time = add_view(times, None)
        acc_time = add_accessor(bv_time, _COMP_FLOAT, n_frames, "SCALAR", [float(times[0])], [float(times[-1])])

        quats_xyzw, transls = _pose_dicts_to_joint_quats_xyzw(pose_frames, n_joints, parents_i)
        samplers = []
        channels = []
        # Root bone position follows J[root] + (frame_transl - base_transl)
        root_loc = J[root_joint_idx][None] + (transls - transls[:1])
        bv_rt = add_view(root_loc.astype(np.float32), None)
        acc_rt = add_accessor(bv_rt, _COMP_FLOAT, n_frames, "VEC3")
        samplers.append({"input": acc_time, "interpolation": "LINEAR", "output": acc_rt})
        channels.append({"sampler": len(samplers) - 1, "target": {"node": 1 + root_joint_idx, "path": "translation"}})

        for j in range(n_joints):
            q_j = np.ascontiguousarray(quats_xyzw[:, j, :], dtype=np.float32)
            # Emit rotation channel for animated joints (or root) to keep asset compact
            if j == root_joint_idx or not np.allclose(q_j[:, :3], 0.0, atol=1e-6):
                bv_q = add_view(q_j, None)
                acc_q = add_accessor(bv_q, _COMP_FLOAT, n_frames, "VEC4")
                samplers.append({"input": acc_time, "interpolation": "LINEAR", "output": acc_q})
                channels.append({"sampler": len(samplers) - 1, "target": {"node": 1 + j, "path": "rotation"}})

        gltf["animations"] = [{"name": clip_name, "samplers": samplers, "channels": channels}]

    while len(buf) % 4 != 0:
        buf.append(0)
    gltf["buffers"] = [{"byteLength": len(buf)}]
    gltf["bufferViews"] = buffer_views
    gltf["accessors"] = accessors

    json_bytes = json.dumps(gltf, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    while len(json_bytes) % 4 != 0:
        json_bytes += b" "

    total_len = 12 + 8 + len(json_bytes) + 8 + len(buf)
    header = struct.pack("<3I", 0x46546C67, 2, total_len)
    c_json = struct.pack("<2I", len(json_bytes), 0x4E4F534A) + json_bytes
    c_bin = struct.pack("<2I", len(buf), 0x004E4942) + bytes(buf)
    stats = {
        "n_verts": int(len(V)),
        "n_faces": int(len(F_u32) // 3),
        "n_joints": int(n_joints),
        "top4_weight_retention": float(retained),
        "n_anim_frames": int(len(pose_frames)) if pose_frames else 0,
        "glb_bytes": int(total_len),
    }
    return header + c_json + c_bin, stats


def export_rigged_glb(
    out_path: str,
    cloth_V_native: np.ndarray,
    faces: np.ndarray,
    weights: np.ndarray,
    body_model,
    src_params: Dict,
    A_src: torch.Tensor,
    transl_src: torch.Tensor,
    scale_src: torch.Tensor,
    pose_off_src: Optional[torch.Tensor] = None,
    pose_frames: Optional[Sequence[Dict]] = None,
    fps: float = 12.0,
    colors: Optional[np.ndarray] = None,
    mesh_name: str = "clothed_human",
    clip_name: str = "animrig_motion",
) -> dict:
    """Unpose `cloth_V_native` into canonical rest space and write a rigged `.glb` asset."""
    with torch.no_grad():
        rest_params = {}
        if "betas" in src_params:
            rest_params["betas"] = src_params["betas"]
        if "expression" in src_params:
            rest_params["expression"] = src_params["expression"]
        J_rest = body_model(rest_params).joints[0].detach().cpu().numpy().astype(np.float32)

        V_rest = unpose(
            torch.as_tensor(cloth_V_native, dtype=torch.float32),
            torch.as_tensor(weights, dtype=torch.float32),
            A_src.detach().cpu().float(),
            transl_src.detach().cpu().float(),
            scale_src.detach().cpu().float(),
            pose_off_src=pose_off_src.detach().cpu().float() if pose_off_src is not None else None,
            method="lbs",
        ).detach().cpu().numpy().astype(np.float32)

    glb_bytes, stats = build_glb_bytes(
        V_rest=V_rest,
        F=faces,
        J_rest=J_rest,
        parents=np.asarray(body_model.parents, dtype=np.int64),
        W=weights,
        pose_frames=pose_frames,
        fps=fps,
        colors=colors,
        mesh_name=mesh_name,
        clip_name=clip_name,
    )
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(glb_bytes)
    return stats
