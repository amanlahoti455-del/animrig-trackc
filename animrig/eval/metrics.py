"""Geometry metrics. All distances are returned in centimetres if `unit_scale=100`
(meshes are in metres).

- p2s:      mean distance from points sampled on the prediction to the GT surface
- chamfer:  0.5 * (pred->GT + GT->pred), point-to-surface in both directions
- normal:   mean (1 - |cos|) between the prediction normal and the GT normal at
            the closest GT point (3D normal consistency error)
- joint-region versions of the above, restricted to GT points near joints
- penetration rate: share of clothed vertices inside the posed body (sdf < 0)
- stretched triangles: share of faces whose longest edge grew by > factor
- volume change: |V_after - V_before| / V_before (closed meshes)
"""
from __future__ import annotations

import numpy as np

from ..geometry.mesh_ops import face_normals, signed_volume
from ..geometry.proximity import BodySDF, closest_points


def sample_surface(V: np.ndarray, F: np.ndarray, n: int, seed: int = 0):
    """Area-weighted uniform samples. Returns points (n,3), face ids (n,)."""
    rng = np.random.default_rng(seed)
    a = 0.5 * np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1)
    fid = rng.choice(len(F), size=n, p=a / a.sum())
    u, v = rng.random(n), rng.random(n)
    flip = u + v > 1
    u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
    tri = V[F[fid]]
    P = tri[:, 0] + u[:, None] * (tri[:, 1] - tri[:, 0]) + v[:, None] * (tri[:, 2] - tri[:, 0])
    return P, fid


def surface_errors(pred_V, pred_F, gt_V, gt_F, n_samples: int = 20000, unit_scale: float = 100.0,
                   seed: int = 0) -> dict:
    Pp, fp = sample_surface(pred_V, pred_F, n_samples, seed)
    Pg, fg = sample_surface(gt_V, gt_F, n_samples, seed + 1)
    np_pred = face_normals(pred_V, pred_F)
    np_gt = face_normals(gt_V, gt_F)

    c_p2g = closest_points(gt_V, gt_F, Pp)
    c_g2p = closest_points(pred_V, pred_F, Pg)
    p2s = c_p2g.distance.mean()
    chamfer = 0.5 * (c_p2g.distance.mean() + c_g2p.distance.mean())
    cos = np.abs(np.einsum("ij,ij->i", np_pred[fp], np_gt[c_p2g.face_id]))
    return {"p2s_cm": float(p2s * unit_scale), "chamfer_cm": float(chamfer * unit_scale),
            "normal_err": float((1 - cos).mean())}


def region_surface_errors(pred_V, pred_F, gt_V, gt_F, centers: np.ndarray, radius: float = 0.10,
                          n_samples: int = 40000, unit_scale: float = 100.0, seed: int = 0) -> dict:
    """Chamfer / p2s restricted to points within `radius` of any centre (e.g. GT joints)."""
    from scipy.spatial import cKDTree

    tree = cKDTree(centers)
    Pp, fp = sample_surface(pred_V, pred_F, n_samples, seed)
    Pg, _ = sample_surface(gt_V, gt_F, n_samples, seed + 1)
    c_p2g = closest_points(gt_V, gt_F, Pp)
    # region membership defined on the GT side so both methods are compared on the same area
    in_p = tree.query(c_p2g.points)[0] < radius
    in_g = tree.query(Pg)[0] < radius
    if in_p.sum() == 0 or in_g.sum() == 0:
        return {"joint_p2s_cm": float("nan"), "joint_chamfer_cm": float("nan")}
    c_g2p = closest_points(pred_V, pred_F, Pg[in_g])
    p2s = c_p2g.distance[in_p].mean()
    ch = 0.5 * (p2s + c_g2p.distance.mean())
    return {"joint_p2s_cm": float(p2s * unit_scale), "joint_chamfer_cm": float(ch * unit_scale)}


def penetration_rate(V: np.ndarray, body_V: np.ndarray, body_F: np.ndarray, mask: np.ndarray | None = None) -> dict:
    sdf, _, _ = BodySDF(body_V, body_F).query(V if mask is None else V[mask])
    return {"pen_rate": float((sdf < 0).mean()), "pen_depth_mean_cm": float(np.clip(-sdf, 0, None).mean() * 100),
            "pen_depth_max_cm": float(np.clip(-sdf, 0, None).max() * 100)}


def stretched_triangles(V_before: np.ndarray, V_after: np.ndarray, F: np.ndarray, factor: float = 2.0) -> dict:
    def longest(V):
        e = np.stack([np.linalg.norm(V[F[:, i]] - V[F[:, (i + 1) % 3]], axis=1) for i in range(3)], 1)
        return e.max(1)

    r = longest(V_after) / np.maximum(longest(V_before), 1e-9)
    return {"stretched_frac": float((r > factor).mean()), "edge_ratio_p99": float(np.percentile(r, 99))}


def volume_change(V_before: np.ndarray, V_after: np.ndarray, F: np.ndarray) -> dict:
    v0, v1 = abs(signed_volume(V_before, F)), abs(signed_volume(V_after, F))
    return {"volume_change_rel": float(abs(v1 - v0) / max(v0, 1e-12))}


def silhouette_iou(mask_pred: np.ndarray, mask_gt: np.ndarray) -> float:
    a, b = mask_pred.astype(bool), mask_gt.astype(bool)
    return float((a & b).sum() / max((a | b).sum(), 1))


def keypoint_reprojection_error(kp_pred_2d: np.ndarray, kp_gt_2d: np.ndarray, conf: np.ndarray | None = None) -> float:
    d = np.linalg.norm(kp_pred_2d - kp_gt_2d, axis=1)
    if conf is None:
        return float(d.mean())
    return float((d * conf).sum() / max(conf.sum(), 1e-9))
