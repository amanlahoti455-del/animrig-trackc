"""End-to-end Track C pipeline for one source image.

    recon (baseline mesh + body params, reconstruction frame)
      |  frame_from_saved_body: similarity recon-frame <-> SMPL-X native frame
      v
    [C2] refine SMPL-X fit (keypoints, silhouette, inside-cloth, priors)      optional
      v
    clothed mesh -> SMPL-X native frame
      v
    [C1/C3] skinning-weight transfer (knn | robust inpainting) + pose correctives
      v
    for each target pose:  re-pose (lbs | dqs)  [C5]
      v
    [C4] penetration resolution + joint-region smoothing                     optional
      v
    outputs in the native frame (+ diagnostics)

Everything here is optimisation / geometry; there is no network training.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import torch

from .body.rotations import axis_angle_to_matrix, matrix_to_axis_angle
from .fit.refine import FrameTransform, RefineConfig, frame_from_saved_body, refine_fit
from .geometry.penetration import resolve_penetration, smooth_joint_regions
from .geometry.proximity import BodySDF
from .skinning.skinning import repose
from .skinning.transfer import transfer

ARTIC_JOINT_IDS = [1, 2, 4, 5, 16, 17, 18, 19]  # hips, knees, shoulders, elbows (SMPL-X)


@dataclass
class TargetSpec:
    name: str
    params: Dict[str, np.ndarray]  # target pose (in the GT world frame if `gt_src_params` given)


@dataclass
class PipelineResult:
    src_params: Dict[str, np.ndarray]
    cloth_V_native: np.ndarray
    faces: np.ndarray
    weights: np.ndarray
    body_src_V: np.ndarray
    body_src_J: np.ndarray
    targets: Dict[str, dict] = field(default_factory=dict)  # name -> {V, body_V, body_J, stats}
    diagnostics: dict = field(default_factory=dict)


def _np(x):
    return x.detach().cpu().numpy() if torch.is_tensor(x) else np.asarray(x)


def target_params_in_our_frame(src_params: Dict, gt_src: Dict, gt_tgt: Dict, keep_shape: bool = True) -> Dict:
    """Build target body params in our frame.

    Articulation (body/hands/jaw) comes from the GT target frame. The root rotation
    is the GT root motion (src -> tgt) applied to our source root:
        R_tgt = R_align R_gt_tgt,  R_align = R_ours_src R_gt_src^T
    Translation is kept (evaluation removes global similarity via joint Procrustes).
    """
    out = {k: np.array(v, copy=True) for k, v in src_params.items()}
    for k in ["body_pose", "left_hand_pose", "right_hand_pose", "jaw_pose", "leye_pose", "reye_pose"]:
        if k in gt_tgt:
            out[k] = np.asarray(gt_tgt[k], np.float32).reshape(1, -1)
    R = lambda a: axis_angle_to_matrix(torch.as_tensor(np.asarray(a, np.float32).reshape(1, 3)))[0]
    R_align = R(src_params["global_orient"]) @ R(gt_src["global_orient"]).T
    out["global_orient"] = matrix_to_axis_angle(R_align @ R(gt_tgt["global_orient"]))[None].numpy()
    if not keep_shape and "betas" in gt_tgt:
        out["betas"] = gt_tgt["betas"]
    return out


def run_pipeline(cfg: dict, body_model, recon, targets: List[TargetSpec], camera=None, mask=None,
                 keypoints=None, gt_src_params: Optional[Dict] = None, device: str = "cpu",
                 log=print) -> PipelineResult:
    diag = {}
    # ---- frame alignment between the baseline output and our SMPL-X ----------------
    frame = frame_from_saved_body(body_model, recon.smplx, recon.body_vertices) \
        if cfg.get("use_saved_body_frame", True) else FrameTransform()
    diag["frame_scale"] = frame.s

    # ---- C2: fit refinement -----------------------------------------------------------
    params = recon.smplx
    rcfg = cfg.get("refine", {})
    if rcfg.get("enabled", False) and camera is not None:
        rc = RefineConfig(**{k: v for k, v in rcfg.items() if k != "enabled"})
        params, hist = refine_fit(body_model, params, camera, recon.vertices, recon.faces, mask=mask,
                                  keypoints=keypoints, frame=frame, cfg=rc, device=device, log=log)
        diag["refine_time_s"] = hist["time_s"]
        diag["refine_final_loss"] = hist["loss"][-1] if hist["loss"] else None

    with torch.no_grad():
        bs = body_model(params)
    body_V = _np(bs.vertices[0]).astype(np.float64)
    body_J = _np(bs.joints[0]).astype(np.float64)
    body_F = np.asarray(body_model.faces)

    # ---- clothed mesh into the SMPL-X native frame -------------------------------------
    V = frame.inverse(recon.vertices.astype(np.float64))
    F = recon.faces

    # ---- C1 / C3: skinning-weight transfer ---------------------------------------------
    tcfg = dict(cfg.get("transfer", {"method": "knn", "k": 5}))
    method = tcfg.pop("method")
    tr = transfer(method, V, F, body_V, body_F, np.asarray(body_model.lbs_weights, np.float64), **tcfg)
    diag["transfer"] = tr.info
    W = torch.as_tensor(tr.weights, dtype=torch.float32)

    use_pc = cfg.get("pose_correctives", True)
    po_src = torch.as_tensor(tr.interp @ _np(bs.pose_offsets[0]), dtype=torch.float32) if use_pc else None

    sdf_src = None
    pcfg = cfg.get("penetration", {})
    if pcfg.get("enabled", False) and pcfg.get("mode", "absolute") == "relative":
        sdf_src, _, _ = BodySDF(body_V, body_F).query(V)

    res = PipelineResult(params, V, F, tr.weights, body_V, body_J, diagnostics=diag)
    skin = cfg.get("skinning", "lbs")
    Vt_src = torch.as_tensor(V, dtype=torch.float32)

    A_src = bs.A[0].detach().cpu()
    t_src = bs.transl[0].detach().cpu()
    s_src = bs.scale[0].detach().cpu()

    for tgt in targets:
        tp = target_params_in_our_frame(params, gt_src_params, tgt.params) if gt_src_params is not None else tgt.params
        with torch.no_grad():
            bt = body_model(tp)
        po_tgt = torch.as_tensor(tr.interp @ _np(bt.pose_offsets[0]), dtype=torch.float32) if use_pc else None
        Vp = repose(Vt_src, W, A_src, bt.A[0].detach().cpu(), t_src, s_src,
                    bt.transl[0].detach().cpu(), bt.scale[0].detach().cpu(),
                    po_src, po_tgt, method=skin).detach().cpu().numpy().astype(np.float64)
        btV = _np(bt.vertices[0]).astype(np.float64)
        btJ = _np(bt.joints[0]).astype(np.float64)
        stats = {}
        # ---- C4: post-processing -------------------------------------------------------
        if cfg.get("joint_smoothing", {}).get("enabled", False):
            js = cfg["joint_smoothing"]
            Vp = smooth_joint_regions(Vp, F, btJ[[i for i in ARTIC_JOINT_IDS if i < len(btJ)] or list(range(len(btJ)))], radius=js.get("radius", 0.08),
                                      iterations=js.get("iterations", 2), lam=js.get("lam", 0.3))
        if pcfg.get("enabled", False):
            Vp, pst = resolve_penetration(Vp, F, btV, body_F, eps=pcfg.get("eps", 0.002),
                                          rounds=pcfg.get("rounds", 3), smooth_iters=pcfg.get("smooth_iters", 2),
                                          sdf_src=sdf_src, mode=pcfg.get("mode", "absolute"),
                                          max_push=pcfg.get("max_push", 0.10))
            stats.update(pst)
        res.targets[tgt.name] = {"V": Vp, "body_V": btV, "body_J": btJ, "params": tp, "stats": stats}
    return res
