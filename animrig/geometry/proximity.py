"""Closest-point queries and a signed distance to a body mesh.

Uses trimesh (needs `rtree`). The sign is taken from the normal of the closest
face, which is robust for SMPL-X style bodies that are almost watertight (a
winding-number sign would be cleaner but is much slower in pure Python).
If `pysdf` is installed it is used for the distance magnitude + sign instead.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .mesh_ops import face_normals


@dataclass
class ClosestPointResult:
    points: np.ndarray       # (P,3) closest point on surface
    distance: np.ndarray     # (P,) unsigned distance
    face_id: np.ndarray      # (P,) face index
    barycentric: np.ndarray  # (P,3) barycentric coords in that face


def _barycentric(p, a, b, c):
    v0, v1, v2 = b - a, c - a, p - a
    d00 = np.einsum("ij,ij->i", v0, v0)
    d01 = np.einsum("ij,ij->i", v0, v1)
    d11 = np.einsum("ij,ij->i", v1, v1)
    d20 = np.einsum("ij,ij->i", v2, v0)
    d21 = np.einsum("ij,ij->i", v2, v1)
    den = d00 * d11 - d01 * d01 + 1e-20
    v = (d11 * d20 - d01 * d21) / den
    w = (d00 * d21 - d01 * d20) / den
    u = 1.0 - v - w
    bc = np.stack([u, v, w], 1)
    bc = np.clip(bc, 0, 1)
    return bc / bc.sum(1, keepdims=True)


def closest_points(V: np.ndarray, F: np.ndarray, P: np.ndarray, chunk: int = 50000) -> ClosestPointResult:
    import trimesh

    mesh = trimesh.Trimesh(V, F, process=False)
    pts, dist, fid = [], [], []
    for s in range(0, len(P), chunk):
        c, d, f = trimesh.proximity.closest_point(mesh, P[s:s + chunk])
        pts.append(c)
        dist.append(d)
        fid.append(f)
    pts = np.concatenate(pts)
    dist = np.concatenate(dist)
    fid = np.concatenate(fid).astype(np.int64)
    tri = F[fid]
    bc = _barycentric(pts, V[tri[:, 0]], V[tri[:, 1]], V[tri[:, 2]])
    return ClosestPointResult(pts, dist, fid, bc)


class BodySDF:
    """Signed distance to a (posed) body mesh. Negative = inside the body."""

    def __init__(self, V: np.ndarray, F: np.ndarray):
        self.V = np.asarray(V, np.float64)
        self.F = np.asarray(F, np.int64)
        self.fn = face_normals(self.V, self.F)
        self._pysdf = None
        try:  # optional fast path
            from pysdf import SDF  # type: ignore

            self._pysdf = SDF(self.V.astype(np.float32), self.F.astype(np.uint32), robust=True)
        except Exception:
            self._pysdf = None

    def query(self, P: np.ndarray):
        """Return (sdf (P,), closest points (P,3), outward direction (P,3))."""
        cp = closest_points(self.V, self.F, P)
        diff = P - cp.points
        n = self.fn[cp.face_id]
        if self._pysdf is not None:
            # pysdf: positive inside -> flip
            sdf = -self._pysdf(P.astype(np.float32)).astype(np.float64)
        else:
            sign = np.sign(np.einsum("ij,ij->i", diff, n))
            sign[sign == 0] = 1.0
            sdf = sign * cp.distance
        # outward direction: from surface towards outside
        sgn = np.sign(sdf)
        sgn[sgn == 0] = 1.0
        d = np.where(cp.distance[:, None] > 1e-9, diff / (cp.distance[:, None] + 1e-12) * sgn[:, None], n)
        return sdf, cp.points, d
