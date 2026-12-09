"""Evaluation of one sample (source reconstruction + every re-posed target).

Protocol (docs/EVALUATION.md):
  * alignment: similarity Procrustes predicted SMPL-X joints -> GT SMPL-X joints
    of the same frame (22 body joints), applied to the clothed mesh;
    optional rigid ICP refinement ("+icp" metrics) as in ICON/ECON.
  * metrics: chamfer, p2s (cm), normal error; joint-region chamfer/p2s within
    `joint_radius` of the GT articulation joints; penetration rate against our
    posed body; stretched triangles; volume change.
  * reference rows: the re-posed SMPL-X body alone (error floor of a
    perfect-skinning, no-cloth-dynamics model).
"""
from __future__ import annotations

import numpy as np

from .align import apply_similarity, icp_rigid, procrustes
from .metrics import (penetration_rate, region_surface_errors, stretched_triangles, surface_errors,
                      volume_change)

BODY_JOINTS = list(range(22))
ARTIC = [1, 2, 4, 5, 16, 17, 18, 19]


def _ids(ids, n):
    sel = [i for i in ids if i < n]
    return sel if sel else list(range(n))


def align_to_gt(pred_V, pred_J, gt_J, use_icp=False, gt_V=None, gt_F=None, mode="joints"):
    if mode == "joints":
        ids = _ids(BODY_JOINTS, min(len(pred_J), len(gt_J)))
        s, R, t = procrustes(pred_J[ids], gt_J[ids], scale=True)
        V = apply_similarity(pred_V, s, R, t)
    else:  # "none": prediction already in the GT frame (synthetic tests, oracle settings)
        V = np.array(pred_V, copy=True)
    if use_icp and gt_V is not None:
        R2, t2 = icp_rigid(V, gt_V, gt_F)
        V = V @ R2.T + t2
    return V


def evaluate_mesh(pred_V, pred_F, pred_J, gt_V, gt_F, gt_J, cfg: dict, prefix: str = "") -> dict:
    n = cfg.get("n_samples", 20000)
    out = {}
    mode = cfg.get("align", "joints")
    Va = align_to_gt(pred_V, pred_J, gt_J, mode=mode)
    out.update({prefix + k: v for k, v in surface_errors(Va, pred_F, gt_V, gt_F, n).items()})
    out.update({prefix + k: v for k, v in region_surface_errors(
        Va, pred_F, gt_V, gt_F, gt_J[_ids(ARTIC, len(gt_J))], radius=cfg.get("joint_radius", 0.10), n_samples=2 * n).items()})
    if cfg.get("icp", True):
        Vi = align_to_gt(pred_V, pred_J, gt_J, True, gt_V, gt_F, mode=mode)
        out.update({prefix + "icp_" + k: v for k, v in surface_errors(Vi, pred_F, gt_V, gt_F, n).items()})
    return out


def evaluate_sample(result, body_faces, gt_src, gt_src_J, gt_targets: dict, cfg: dict) -> dict:
    """gt_src: (V,F) scan of the source frame; gt_targets: name -> (V, F, J)."""
    m = {"source": evaluate_mesh(result.cloth_V_native, result.faces, result.body_src_J,
                                 gt_src[0], gt_src[1], gt_src_J, cfg),
         "diagnostics": result.diagnostics, "targets": {}}
    for name, t in result.targets.items():
        gV, gF, gJ = gt_targets[name]
        r = evaluate_mesh(t["V"], result.faces, t["body_J"], gV, gF, gJ, cfg)
        r.update(penetration_rate(t["V"], t["body_V"], body_faces))
        r.update(stretched_triangles(result.cloth_V_native, t["V"], result.faces))
        r.update(volume_change(result.cloth_V_native, t["V"], result.faces))
        r.update({"post_" + k: v for k, v in t["stats"].items()})
        # reference: posed SMPL-X body alone
        r.update(evaluate_mesh(t["body_V"], body_faces, t["body_J"], gV, gF, gJ, {**cfg, "icp": False},
                               prefix="bodyonly_"))
        m["targets"][name] = r
    return m
