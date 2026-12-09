"""Parametric body model wrapper.

We need more than `smplx.SMPLX.forward` returns: the per-joint relative
transforms A (posed = A @ rest), the rest-pose shaped vertices and the pose
corrective offsets. So we re-run the SMPL-X LBS steps with the helpers from
the `smplx` package.

Parameter dictionary convention (all axis-angle, torch or numpy, batch dim B):
    global_orient (B,3)  body_pose (B,63)  jaw_pose (B,3)  leye_pose (B,3)
    reye_pose (B,3)  left_hand_pose (B,45)  right_hand_pose (B,45)
    betas (B,n_betas)  expression (B,n_expr)  transl (B,3)  scale (B,1) optional
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
import torch

POSE_KEYS = [
    ("global_orient", 3), ("body_pose", 63), ("jaw_pose", 3), ("leye_pose", 3),
    ("reye_pose", 3), ("left_hand_pose", 45), ("right_hand_pose", 45),
]

# SMPL-X joint indices that matter for joint-region metrics / smoothing
SMPLX_JOINTS = {
    "pelvis": 0, "left_hip": 1, "right_hip": 2, "spine1": 3, "left_knee": 4, "right_knee": 5,
    "spine2": 6, "left_ankle": 7, "right_ankle": 8, "spine3": 9, "left_foot": 10, "right_foot": 11,
    "neck": 12, "left_collar": 13, "right_collar": 14, "head": 15, "left_shoulder": 16,
    "right_shoulder": 17, "left_elbow": 18, "right_elbow": 19, "left_wrist": 20, "right_wrist": 21,
}
ARTICULATION_JOINTS = ["left_hip", "right_hip", "left_knee", "right_knee", "left_shoulder",
                       "right_shoulder", "left_elbow", "right_elbow"]


@dataclass
class BodyOutput:
    vertices: torch.Tensor      # (B,V,3) posed vertices (with transl/scale)
    joints: torch.Tensor        # (B,J,3) posed joints (with transl/scale)
    A: torch.Tensor             # (B,J,4,4) relative transforms rest->posed (no transl/scale)
    v_shaped: torch.Tensor      # (B,V,3) rest-pose shaped vertices
    pose_offsets: torch.Tensor  # (B,V,3) pose-corrective offsets (rest space)
    transl: torch.Tensor        # (B,3)
    scale: torch.Tensor         # (B,1)


def to_tensor_params(params: Dict, device="cpu", dtype=torch.float32, n_betas=10, n_expr=10) -> Dict[str, torch.Tensor]:
    """Normalise a parameter dict: tensors, batch dim, zero-fill missing keys."""
    out = {}
    B = None
    for k, v in params.items():
        if v is None:
            continue
        t = torch.as_tensor(np.asarray(v) if not torch.is_tensor(v) else v, dtype=dtype, device=device)
        if t.ndim == 1:
            t = t[None]
        if t.ndim == 3 and t.shape[-1] == 3:  # (B,J,3) -> (B,J*3)
            t = t.reshape(t.shape[0], -1)
        out[k] = t
        B = t.shape[0] if B is None else B
    B = B or 1
    for k, d in POSE_KEYS:
        if k not in out:
            out[k] = torch.zeros(B, d, dtype=dtype, device=device)
    out.setdefault("betas", torch.zeros(B, n_betas, dtype=dtype, device=device))
    out.setdefault("expression", torch.zeros(B, n_expr, dtype=dtype, device=device))
    out.setdefault("transl", torch.zeros(B, 3, dtype=dtype, device=device))
    out.setdefault("scale", torch.ones(B, 1, dtype=dtype, device=device))
    if out["betas"].shape[1] < n_betas:
        out["betas"] = torch.nn.functional.pad(out["betas"], (0, n_betas - out["betas"].shape[1]))
    out["betas"] = out["betas"][:, :n_betas]
    if out["expression"].shape[1] < n_expr:
        out["expression"] = torch.nn.functional.pad(out["expression"], (0, n_expr - out["expression"].shape[1]))
    out["expression"] = out["expression"][:, :n_expr]
    return out


def full_pose(p: Dict[str, torch.Tensor]) -> torch.Tensor:
    return torch.cat([p[k] for k, _ in POSE_KEYS], dim=1)


class SMPLXBody(torch.nn.Module):
    """SMPL-X with access to LBS internals. Requires the official model files."""

    def __init__(self, model_dir: str, gender: str = "neutral", n_betas: int = 10, n_expr: int = 10,
                 device: str = "cpu"):
        super().__init__()
        import smplx

        self.layer = smplx.create(model_dir, model_type="smplx", gender=gender, use_pca=False,
                                  num_betas=n_betas, num_expression_coeffs=n_expr,
                                  flat_hand_mean=True, use_face_contour=False).to(device)
        self.n_betas, self.n_expr = n_betas, n_expr
        self.device = device
        L = self.layer
        self.faces = L.faces_tensor.long().cpu().numpy()
        self.parents = L.parents.cpu().numpy()
        self.lbs_weights = L.lbs_weights.detach().cpu().numpy()          # (V,J)
        self.posedirs = L.posedirs.detach()                               # (P,V*3)
        self.num_joints = self.lbs_weights.shape[1]

    def forward(self, params: Dict) -> BodyOutput:
        from smplx.lbs import batch_rigid_transform, batch_rodrigues, blend_shapes, vertices2joints

        L = self.layer
        p = to_tensor_params(params, device=self.device, n_betas=self.n_betas, n_expr=self.n_expr)
        B = p["betas"].shape[0]
        shape_comp = torch.cat([p["betas"], p["expression"]], dim=1)
        shapedirs = torch.cat([L.shapedirs, L.expr_dirs], dim=-1)
        v_shaped = L.v_template[None] + blend_shapes(shape_comp, shapedirs)
        J = vertices2joints(L.J_regressor, v_shaped)
        rot = batch_rodrigues(full_pose(p).reshape(-1, 3)).reshape(B, -1, 3, 3)
        eye = torch.eye(3, device=rot.device, dtype=rot.dtype)
        pose_feature = (rot[:, 1:] - eye).reshape(B, -1)
        pose_offsets = (pose_feature @ L.posedirs).reshape(B, -1, 3)
        v_posed = v_shaped + pose_offsets
        J_t, A = batch_rigid_transform(rot, J, L.parents, dtype=rot.dtype)
        W = L.lbs_weights[None].expand(B, -1, -1)
        T = (W @ A.reshape(B, -1, 16)).reshape(B, -1, 4, 4)
        vh = torch.nn.functional.pad(v_posed, (0, 1), value=1.0)
        verts = (T @ vh[..., None])[:, :, :3, 0]
        s = p["scale"].reshape(B, 1, 1)
        t = p["transl"][:, None]
        return BodyOutput(verts * s + t, J_t * s + t, A, v_shaped, pose_offsets, p["transl"], p["scale"])


class ToyBody(torch.nn.Module):
    """Synthetic articulated body for tests: a 2-bone tube along +x.

    Joint 0 = root at x=0, joint 1 = 'elbow' at x=1. Same interface as SMPLXBody,
    so the whole pipeline can be unit-tested without SMPL-X model files.
    """

    def __init__(self, radius=0.2, length=2.0, n_ring=24, n_len=41):
        super().__init__()
        xs = np.linspace(0, length, n_len)
        th = np.linspace(0, 2 * np.pi, n_ring, endpoint=False)
        V = np.stack([np.repeat(xs, n_ring), radius * np.tile(np.cos(th), n_len),
                      radius * np.tile(np.sin(th), n_len)], 1)
        F = []
        for i in range(n_len - 1):
            for j in range(n_ring):
                a, b = i * n_ring + j, i * n_ring + (j + 1) % n_ring
                c, d = a + n_ring, b + n_ring
                F += [[a, b, c], [b, d, c]]  # outward-facing
        # caps
        V = np.vstack([V, [[0, 0, 0], [length, 0, 0]]])
        c0, c1 = len(V) - 2, len(V) - 1
        for j in range(n_ring):
            F.append([c0, (j + 1) % n_ring, j])
            last = (n_len - 1) * n_ring
            F.append([c1, last + j, last + (j + 1) % n_ring])
        self.v_template = torch.tensor(V, dtype=torch.float32)
        self.faces = np.asarray(F, np.int64)
        x = V[:, 0] / length
        w1 = np.clip((x - 0.4) / 0.2, 0, 1)  # blend around the elbow
        self.lbs_weights = np.stack([1 - w1, w1], 1).astype(np.float32)
        self.parents = np.array([-1, 0])
        self.joints_rest = torch.tensor([[0, 0, 0], [length / 2, 0, 0]], dtype=torch.float32)
        self.num_joints = 2
        self.posedirs = None

    def forward(self, params: Dict) -> BodyOutput:
        from .rotations import axis_angle_to_matrix

        def _t(k):
            v = params.get(k, np.zeros(3))
            return (v if torch.is_tensor(v) else torch.as_tensor(np.asarray(v), dtype=torch.float32)).float()

        g = _t("global_orient").reshape(-1, 3)[:1]
        e = _t("body_pose").reshape(-1, 3)[:1]
        transl = _t("transl").reshape(1, 3)
        R0, R1 = axis_angle_to_matrix(g)[0], axis_angle_to_matrix(e)[0]
        J0, J1 = self.joints_rest
        bottom = torch.tensor([[0.0, 0.0, 0.0, 1.0]])
        G0 = torch.cat([torch.cat([R0, J0[:, None]], 1), bottom], 0)
        L1 = torch.cat([torch.cat([R1, (J1 - J0)[:, None]], 1), bottom], 0)
        G1 = G0 @ L1
        G = torch.stack([G0, G1])
        tA = G[:, :3, 3] - (G[:, :3, :3] @ self.joints_rest[..., None])[..., 0]
        A = torch.cat([torch.cat([G[:, :3, :3], tA[..., None]], 2), G[:, 3:4, :]], 1)
        W = torch.tensor(self.lbs_weights)
        T = (W @ A.reshape(2, 16)).reshape(-1, 4, 4)
        vh = torch.nn.functional.pad(self.v_template, (0, 1), value=1.0)
        verts = (T @ vh[..., None])[:, :3, 0]
        joints = G[:, :3, 3]
        zero = torch.zeros_like(self.v_template)
        return BodyOutput((verts + transl)[None], (joints + transl)[None], A[None], self.v_template[None],
                          zero[None], transl, torch.ones(1, 1))
