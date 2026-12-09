"""Alignment of a prediction to ground truth before computing errors.

Protocol (documented in docs/EVALUATION.md):
  1. Similarity Procrustes (scale, rotation, translation) between the predicted
     body joints and the ground-truth body joints (SMPL-X fit of the GT frame).
     This removes the depth/scale ambiguity of single-image reconstruction
     without looking at the clothed geometry being evaluated.
  2. Optional rigid ICP of the clothed mesh to the scan (ICON/ECON style), a
     few iterations, reported as a separate setting.
"""
from __future__ import annotations

import numpy as np


def procrustes(X: np.ndarray, Y: np.ndarray, scale: bool = True, weights: np.ndarray | None = None):
    """Find s,R,t minimising sum w ||s R X + t - Y||^2. Returns (s, R, t)."""
    w = np.ones(len(X)) if weights is None else weights
    w = w / w.sum()
    mx = (w[:, None] * X).sum(0)
    my = (w[:, None] * Y).sum(0)
    Xc, Yc = X - mx, Y - my
    C = (w[:, None] * Yc).T @ Xc
    U, S, Vt = np.linalg.svd(C)
    D = np.eye(3)
    D[2, 2] = np.sign(np.linalg.det(U @ Vt))
    R = U @ D @ Vt
    if scale:
        var = (w * (Xc ** 2).sum(1)).sum()
        s = float((S * np.diag(D)).sum() / max(var, 1e-12))
    else:
        s = 1.0
    t = my - s * R @ mx
    return s, R, t


def apply_similarity(V: np.ndarray, s: float, R: np.ndarray, t: np.ndarray) -> np.ndarray:
    return s * V @ R.T + t


def icp_rigid(src_V: np.ndarray, tgt_V: np.ndarray, tgt_F: np.ndarray | None = None, iterations: int = 20,
              n_samples: int = 5000, seed: int = 0):
    """Rigid ICP of src points to the target surface (or point set). Returns (R, t)."""
    from scipy.spatial import cKDTree

    rng = np.random.default_rng(seed)
    idx = rng.choice(len(src_V), size=min(n_samples, len(src_V)), replace=False)
    P = src_V[idx].copy()
    R_tot, t_tot = np.eye(3), np.zeros(3)
    tree = None if tgt_F is not None else cKDTree(tgt_V)
    for _ in range(iterations):
        if tgt_F is not None:
            from ..geometry.proximity import closest_points

            Q = closest_points(tgt_V, tgt_F, P).points
        else:
            Q = tgt_V[tree.query(P)[1]]
        d = np.linalg.norm(P - Q, axis=1)
        keep = d < np.percentile(d, 90)  # trim outliers
        _, R, t = procrustes(P[keep], Q[keep], scale=False)
        P = P @ R.T + t
        R_tot, t_tot = R @ R_tot, R @ t_tot + t
    return R_tot, t_tot
