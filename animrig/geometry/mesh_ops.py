"""Basic mesh operations in numpy/scipy (no compiled dependencies).

All functions take vertices V (N,3) float and faces F (M,3) int.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp


def face_normals(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    e1 = V[F[:, 1]] - V[F[:, 0]]
    e2 = V[F[:, 2]] - V[F[:, 0]]
    n = np.cross(e1, e2)
    return n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-12)


def face_areas(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    e1 = V[F[:, 1]] - V[F[:, 0]]
    e2 = V[F[:, 2]] - V[F[:, 0]]
    return 0.5 * np.linalg.norm(np.cross(e1, e2), axis=1)


def vertex_normals(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    """Area-weighted vertex normals."""
    e1 = V[F[:, 1]] - V[F[:, 0]]
    e2 = V[F[:, 2]] - V[F[:, 0]]
    fn = np.cross(e1, e2)  # length = 2*area -> area weighting
    vn = np.zeros_like(V)
    for k in range(3):
        np.add.at(vn, F[:, k], fn)
    return vn / (np.linalg.norm(vn, axis=1, keepdims=True) + 1e-12)


def edges(F: np.ndarray) -> np.ndarray:
    """Unique undirected edges (E,2)."""
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]], axis=0)
    e = np.sort(e, axis=1)
    return np.unique(e, axis=0)


def cotangent_laplacian(V: np.ndarray, F: np.ndarray, clamp: float = 1e3) -> sp.csr_matrix:
    """Positive semi-definite cotangent Laplacian L (N,N), L = D - W.

    w_ij = 0.5 * (cot a_ij + cot b_ij). Cotangents are clamped to keep the
    matrix well conditioned on poor-quality scan / reconstruction meshes.
    """
    n = V.shape[0]
    rows, cols, vals = [], [], []
    for k in range(3):
        i, j, o = F[:, (k + 1) % 3], F[:, (k + 2) % 3], F[:, k]
        u = V[i] - V[o]
        v = V[j] - V[o]
        cos = np.einsum("ij,ij->i", u, v)
        sin = np.linalg.norm(np.cross(u, v), axis=1)
        cot = np.clip(cos / (sin + 1e-12), -clamp, clamp)
        rows += [i, j]
        cols += [j, i]
        vals += [0.5 * cot, 0.5 * cot]
    rows = np.concatenate(rows)
    cols = np.concatenate(cols)
    vals = np.concatenate(vals)
    W = sp.coo_matrix((vals, (rows, cols)), shape=(n, n)).tocsr()
    D = sp.diags(np.asarray(W.sum(axis=1)).ravel())
    return (D - W).tocsr()


def uniform_laplacian(F: np.ndarray, n: int) -> sp.csr_matrix:
    """Uniform (graph) Laplacian L = D - A."""
    e = edges(F)
    A = sp.coo_matrix((np.ones(len(e) * 2), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(n, n)).tocsr()
    A.data[:] = 1.0
    D = sp.diags(np.asarray(A.sum(axis=1)).ravel())
    return (D - A).tocsr()


def mass_matrix(V: np.ndarray, F: np.ndarray) -> sp.csr_matrix:
    """Lumped (barycentric) mass matrix."""
    a = face_areas(V, F) / 3.0
    m = np.zeros(V.shape[0])
    for k in range(3):
        np.add.at(m, F[:, k], a)
    return sp.diags(np.maximum(m, 1e-12)).tocsr()


def signed_volume(V: np.ndarray, F: np.ndarray) -> float:
    """Signed volume via divergence theorem (meaningful for closed meshes)."""
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0)


def laplacian_smooth(V: np.ndarray, F: np.ndarray, mask: np.ndarray | None = None,
                     iterations: int = 3, lam: float = 0.5) -> np.ndarray:
    """Explicit uniform Laplacian smoothing on the vertices selected by `mask`."""
    n = V.shape[0]
    L = uniform_laplacian(F, n)
    deg = np.asarray(L.diagonal()).ravel()
    A = sp.diags(deg) - L
    out = V.copy()
    sel = np.ones(n, bool) if mask is None else mask.astype(bool)
    for _ in range(iterations):
        avg = (A @ out) / np.maximum(deg, 1)[:, None]
        out[sel] = out[sel] + lam * (avg[sel] - out[sel])
    return out


def connected_components(F: np.ndarray, n: int) -> np.ndarray:
    from scipy.sparse.csgraph import connected_components as cc
    e = edges(F)
    A = sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n))
    _, labels = cc(A, directed=False)
    return labels
