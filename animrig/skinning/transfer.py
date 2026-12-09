"""Skinning-weight transfer from the fitted body (SMPL-X) to the clothed mesh.

Two methods:

1. `transfer_knn` (baseline, ECON `apps/avatarizer.py` style): every clothed
   vertex takes an inverse-distance weighted average of the weights of its k
   nearest body vertices.

2. `transfer_robust` (our main improvement, C3): Robust Skin Weights Transfer
   via Weight Inpainting (Abdrashitov et al., SIGGRAPH Asia 2023).
   a) For every clothed vertex find the closest point on the body surface.
      Copy the (barycentric-interpolated) body weights only if the match is
      reliable: distance < d_max AND the normals agree (angle < theta_max).
   b) Inpaint the weights of the remaining vertices by minimising a smoothness
      energy with the reliable weights as hard constraints:

          min_W  tr(W^T Q W)   s.t.  W_K = W_K^copied,
          Q = L + L M^{-1} L      (L = PSD cotangent Laplacian, M = mass matrix)

      i.e. solve  Q_UU W_U = - Q_UK W_K  (one sparse factorisation, J RHS).
   c) Clamp to [0,1], renormalise rows, optionally smooth near the boundary
      of the inpainted region.

Both return a `TransferResult` with the weights W (N,J) and a sparse matrix
`interp` (N,V_body) used to carry any other per-vertex body attribute (e.g.
pose-corrective offsets) to the clothed mesh.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.spatial import cKDTree

from ..geometry.mesh_ops import (connected_components, cotangent_laplacian, mass_matrix,
                                 uniform_laplacian, vertex_normals)
from ..geometry.proximity import closest_points


@dataclass
class TransferResult:
    weights: np.ndarray            # (N,J)
    interp: sp.csr_matrix          # (N,V_body)
    reliable: np.ndarray           # (N,) bool, True where weights were copied
    info: dict = field(default_factory=dict)


def _normalise(W: np.ndarray, prune: float = 0.0) -> np.ndarray:
    W = np.clip(W, 0.0, 1.0)
    if prune > 0:
        W[W < prune] = 0.0
    s = W.sum(1, keepdims=True)
    bad = s[:, 0] < 1e-8
    W = W / np.maximum(s, 1e-8)
    if bad.any():
        W[bad] = 0.0
        W[bad, 0] = 1.0  # fall back to root joint
    return W


def transfer_knn(V: np.ndarray, body_V: np.ndarray, body_W: np.ndarray, k: int = 5) -> TransferResult:
    tree = cKDTree(body_V)
    d, idx = tree.query(V, k=k)
    if k == 1:
        d, idx = d[:, None], idx[:, None]
    w = 1.0 / np.maximum(d, 1e-6)
    w = w / w.sum(1, keepdims=True)
    N = V.shape[0]
    interp = sp.csr_matrix((w.ravel(), (np.repeat(np.arange(N), k), idx.ravel())), shape=(N, body_V.shape[0]))
    W = np.asarray(interp @ body_W)
    return TransferResult(_normalise(W), interp, np.ones(N, bool), {"method": "knn", "k": k})


def _closest_point_interp(V, body_V, body_F):
    cp = closest_points(body_V, body_F, V)
    tri = body_F[cp.face_id]
    N = V.shape[0]
    interp = sp.csr_matrix((cp.barycentric.ravel(), (np.repeat(np.arange(N), 3), tri.ravel())),
                           shape=(N, body_V.shape[0]))
    return cp, interp


def transfer_robust(V: np.ndarray, F: np.ndarray, body_V: np.ndarray, body_F: np.ndarray, body_W: np.ndarray,
                    dist_thresh: float = 0.05, dist_relative: bool = True, angle_thresh_deg: float = 30.0,
                    allow_flipped_normals: bool = False, laplacian: str = "cotangent",
                    smooth_iters: int = 10, smooth_alpha: float = 0.2, smooth_rings: int = 2,
                    prune: float = 1e-4, regularisation: float = 1e-8) -> TransferResult:
    """Robust weight transfer with harmonic-style inpainting. See module docstring."""
    N = V.shape[0]
    cp, interp = _closest_point_interp(V, body_V, body_F)
    W_copy = np.asarray(interp @ body_W)

    # --- (a) reliability test -------------------------------------------------
    diag = np.linalg.norm(V.max(0) - V.min(0))
    d_max = dist_thresh * diag if dist_relative else dist_thresh
    n_tgt = vertex_normals(V, F)
    n_body_v = vertex_normals(body_V, body_F)
    n_src = np.asarray(interp @ n_body_v)
    n_src /= np.linalg.norm(n_src, axis=1, keepdims=True) + 1e-12
    cosang = np.einsum("ij,ij->i", n_tgt, n_src)
    if allow_flipped_normals:
        cosang = np.abs(cosang)
    reliable = (cp.distance <= d_max) & (cosang >= np.cos(np.deg2rad(angle_thresh_deg)))

    # components with no reliable vertex cannot be inpainted -> copy closest-point weights
    comp = connected_components(F, N)
    has_known = np.zeros(comp.max() + 1, bool)
    has_known[comp[reliable]] = True
    orphan = ~has_known[comp]
    reliable = reliable | orphan
    # unreferenced vertices (not in any face) also get copied weights
    used = np.zeros(N, bool)
    used[F.ravel()] = True
    reliable |= ~used

    info = {"method": "robust", "d_max": float(d_max), "frac_reliable": float(reliable.mean()),
            "n_orphan_vertices": int(orphan.sum())}

    W = W_copy.copy()
    U = np.where(~reliable)[0]
    K = np.where(reliable)[0]
    if len(U) > 0:
        # --- (b) inpainting ---------------------------------------------------
        if laplacian == "cotangent":
            L = cotangent_laplacian(V, F)
        else:
            L = uniform_laplacian(F, N)
        M = mass_matrix(V, F)
        Minv = sp.diags(1.0 / M.diagonal())
        Q = (L + L @ Minv @ L).tocsr()
        Q_UU = Q[U][:, U] + regularisation * sp.eye(len(U))
        Q_UK = Q[U][:, K]
        rhs = -(Q_UK @ W_copy[K])
        try:
            solve = spla.factorized(Q_UU.tocsc())
            W_U = np.stack([solve(rhs[:, j]) for j in range(rhs.shape[1])], 1)
        except Exception as e:  # numerical failure -> fall back to uniform Laplacian solve
            info["solver_fallback"] = repr(e)
            Lu = uniform_laplacian(F, N)
            A = (Lu[U][:, U] + 1e-6 * sp.eye(len(U))).tocsc()
            b = -(Lu[U][:, K] @ W_copy[K])
            solve = spla.factorized(A)
            W_U = np.stack([solve(b[:, j]) for j in range(b.shape[1])], 1)
        W[U] = W_U
        W = _normalise(W)

        # --- (c) optional smoothing near the inpainted region ------------------
        if smooth_iters > 0:
            Lu = uniform_laplacian(F, N)
            Adj = (sp.diags(Lu.diagonal()) - Lu).tocsr()
            region = np.zeros(N, bool)
            region[U] = True
            for _ in range(smooth_rings):
                region |= (Adj @ region.astype(float)) > 0
            deg = np.maximum(Adj.sum(1).A1, 1)
            for _ in range(smooth_iters):
                avg = (Adj @ W) / deg[:, None]
                W[region] = (1 - smooth_alpha) * W[region] + smooth_alpha * avg[region]
            W = _normalise(W)
    W = _normalise(W, prune=prune)
    return TransferResult(W, interp, reliable, info)


def transfer(method: str, V, F, body_V, body_F, body_W, **kw) -> TransferResult:
    if method == "knn":
        return transfer_knn(V, body_V, body_W, k=kw.get("k", 5))
    if method == "robust":
        kw = {k: v for k, v in kw.items() if k != "k"}
        return transfer_robust(V, F, body_V, body_F, body_W, **kw)
    raise ValueError(f"unknown transfer method {method}")
