"""Post-posing clean-up (C4): cloth-body penetration resolution and joint smoothing.

Penetration resolution: let phi_b(x) be the signed distance to the posed body
(negative inside). Every vertex with phi_b(x) < eps is projected out along the
outward direction until phi_b = eps:

    x <- x + (eps - phi_b(x)) * n_out(x)

Optionally ("relative" mode) a vertex that was already inside the body by a
margin in the source frame (e.g. skin vertices where the fit is slightly too
large) is only required to stay as deep as it originally was:
    target_i = min(eps, phi_src_i).
A few rounds of masked Laplacian smoothing + re-projection remove the dents the
projection can leave.
"""
from __future__ import annotations

import numpy as np

from .mesh_ops import laplacian_smooth, uniform_laplacian
from .proximity import BodySDF


def resolve_penetration(V: np.ndarray, F: np.ndarray, body_V: np.ndarray, body_F: np.ndarray,
                        eps: float = 0.002, rounds: int = 3, smooth_iters: int = 2, smooth_lam: float = 0.5,
                        sdf_src: np.ndarray | None = None, mode: str = "absolute",
                        max_push: float = 0.10, final_passes: int = 5):
    """Return (V_fixed, stats). Distances in the mesh units (metres for SMPL-X)."""
    sdf_fn = BodySDF(body_V, body_F)
    target = np.full(V.shape[0], eps)
    if mode == "relative" and sdf_src is not None:
        target = np.minimum(eps, sdf_src)
    out = V.copy()
    sdf0, _, _ = sdf_fn.query(out)
    stats = {"pen_rate_before": float((sdf0 < 0).mean()), "max_depth_before": float(max(0.0, -sdf0.min()))}
    moved_any = np.zeros(len(V), bool)
    n = len(V)
    Lu = uniform_laplacian(F, n)
    adj = (abs(Lu) > 0).astype(float)
    for r in range(rounds):
        sdf, _, d = sdf_fn.query(out)
        bad = sdf < target
        # vertices far inside (> max_push) are likely mis-matched geometry; push but cap
        push = np.clip(target - sdf, 0, max_push)
        out[bad] = out[bad] + push[bad, None] * d[bad]
        moved_any |= bad
        if smooth_iters > 0 and bad.any() and r < rounds - 1:
            region = moved_any | (adj @ moved_any.astype(float) > 0)
            out = laplacian_smooth(out, F, region, iterations=smooth_iters, lam=smooth_lam)
    # final pure-projection passes (no smoothing) for the few vertices that a concave
    # region (e.g. the inside of a bent elbow) pushed onto another face
    for _ in range(final_passes):
        sdf, _, d = sdf_fn.query(out)
        bad = sdf < np.minimum(target, 0.0) + 1e-6 if mode == "relative" else sdf < 0
        if not bad.any():
            break
        push = np.clip(target - sdf, 0, max_push)
        out[bad] = out[bad] + push[bad, None] * d[bad]
    sdf1, _, _ = sdf_fn.query(out)
    stats.update({"pen_rate_after": float((sdf1 < 0).mean()), "max_depth_after": float(max(0.0, -sdf1.min())),
                  "frac_moved": float(moved_any.mean())})
    return out, stats


def joint_region_mask(V: np.ndarray, joints: np.ndarray, radius: float = 0.08) -> np.ndarray:
    """Vertices within `radius` of any of the given joint positions (J,3)."""
    from scipy.spatial import cKDTree

    d, _ = cKDTree(joints).query(V, k=1)
    return d < radius


def smooth_joint_regions(V: np.ndarray, F: np.ndarray, joints: np.ndarray, radius: float = 0.08,
                         iterations: int = 2, lam: float = 0.3) -> np.ndarray:
    mask = joint_region_mask(V, joints, radius)
    return laplacian_smooth(V, F, mask, iterations=iterations, lam=lam)
