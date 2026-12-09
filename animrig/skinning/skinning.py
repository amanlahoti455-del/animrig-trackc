"""Linear blend skinning (LBS), dual quaternion skinning (DQS) and re-posing.

Re-posing a mesh that was reconstructed in a *source* pose to a *target* pose:

    x_rest = T_s,i^{-1} x_i - p_s,i            (unpose; p = pose-corrective offset)
    x'_i   = T_t,i (x_rest + p_t,i)            (pose)

where T_.,i is the per-vertex blended transform of the joint transforms A_j:
    LBS:  T_i = sum_j w_ij A_j
    DQS:  T_i = DQ2Mat( normalise( sum_j w_ij * sign_ij * DQ(A_j) ) )
DQS keeps T_i rigid, which removes the volume loss ("candy wrapper") of LBS
when a joint twists. Kavan et al., I3D 2007.
"""
from __future__ import annotations

from typing import Optional

import torch

from ..body.rotations import matrix_to_quaternion, quat_mul, quaternion_to_matrix


def blend_lbs(A: torch.Tensor, W: torch.Tensor) -> torch.Tensor:
    """A (J,4,4), W (N,J) -> per-vertex transforms (N,4,4)."""
    return (W @ A.reshape(A.shape[0], 16)).reshape(-1, 4, 4)


def _to_dual_quat(A: torch.Tensor):
    qr = matrix_to_quaternion(A[..., :3, :3])
    t = A[..., :3, 3]
    tq = torch.cat([torch.zeros_like(t[..., :1]), t], -1)
    qd = 0.5 * quat_mul(tq, qr)
    return qr, qd


def blend_dqs(A: torch.Tensor, W: torch.Tensor) -> torch.Tensor:
    """Dual quaternion blending. A (J,4,4) rigid, W (N,J) -> (N,4,4) rigid."""
    qr, qd = _to_dual_quat(A)  # (J,4)
    pivot = W.argmax(1)  # (N,) align hemispheres to dominant joint
    sign = torch.sign((qr[None] * qr[pivot][:, None]).sum(-1))  # (N,J)
    sign[sign == 0] = 1
    ws = W * sign
    br = ws @ qr
    bd = ws @ qd
    n = br.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    br, bd = br / n, bd / n
    R = quaternion_to_matrix(br)
    conj = br * torch.tensor([1, -1, -1, -1], dtype=br.dtype, device=br.device)
    t = 2 * quat_mul(bd, conj)[..., 1:]
    T = torch.zeros(W.shape[0], 4, 4, dtype=A.dtype, device=A.device)
    T[:, :3, :3] = R
    T[:, :3, 3] = t
    T[:, 3, 3] = 1
    return T


def blend(A: torch.Tensor, W: torch.Tensor, method: str = "lbs") -> torch.Tensor:
    if method == "lbs":
        return blend_lbs(A, W)
    if method == "dqs":
        return blend_dqs(A, W)
    raise ValueError(method)


def apply_transforms(T: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    return (T[:, :3, :3] @ x[..., None])[..., 0] + T[:, :3, 3]


def repose(verts: torch.Tensor, W: torch.Tensor, A_src: torch.Tensor, A_tgt: torch.Tensor,
           transl_src: torch.Tensor, scale_src: torch.Tensor,
           transl_tgt: torch.Tensor, scale_tgt: torch.Tensor,
           pose_off_src: Optional[torch.Tensor] = None, pose_off_tgt: Optional[torch.Tensor] = None,
           method: str = "lbs") -> torch.Tensor:
    """Re-pose world-space vertices (N,3) from the source body pose to the target pose.

    A_* (J,4,4) relative joint transforms from the body model (no transl/scale).
    pose_off_* (N,3) per-vertex pose-corrective offsets (transferred from the body), optional.
    """
    x = (verts - transl_src.reshape(1, 3)) / scale_src.reshape(1, 1)
    Ts = blend(A_src, W, method)
    Tt = blend(A_tgt, W, method)
    x_rest = apply_transforms(torch.linalg.inv(Ts), x)
    if pose_off_src is not None:
        x_rest = x_rest - pose_off_src
    if pose_off_tgt is not None:
        x_rest = x_rest + pose_off_tgt
    x_t = apply_transforms(Tt, x_rest)
    return x_t * scale_tgt.reshape(1, 1) + transl_tgt.reshape(1, 3)


def unpose(verts: torch.Tensor, W: torch.Tensor, A_src: torch.Tensor, transl_src, scale_src,
           pose_off_src: Optional[torch.Tensor] = None, method: str = "lbs") -> torch.Tensor:
    """Map world-space posed vertices to the canonical (rest) space of the body."""
    x = (verts - transl_src.reshape(1, 3)) / scale_src.reshape(1, 1)
    x_rest = apply_transforms(torch.linalg.inv(blend(A_src, W, method)), x)
    return x_rest - pose_off_src if pose_off_src is not None else x_rest
