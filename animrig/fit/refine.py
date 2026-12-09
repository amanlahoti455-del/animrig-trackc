"""C2: SMPL-X fit refinement (optimisation, no training).

Starting from the baseline's body fit (ECON / SMPLer-X / LHM), minimise

  E(theta, beta, t) = l_kp   * sum_k w_k c_k rho( ||Pi(J_k) - x_k|| )        2D keypoints (GMoF robust)
                    + l_sil  * (1 - softIoU(S(body), M))                    person silhouette
                    + l_in   * mean_{v outside cloth} ||v - y_v||^2          body stays inside the clothed mesh
                    + l_init * ||theta - theta_0||^2                         stay near the initial fit
                    + l_ang  * sum exp(+-theta_{elbow,knee})^2               SMPLify joint-limit prior
                    + l_beta * ||beta||^2                                    shape prior

Stage 1 optimises global orientation + translation, stage 2 everything.
The body is expressed in the *reconstruction frame* through a fixed similarity
(s, R, t) found by Procrustes between the SMPL-X we rebuild from the baseline
parameters and the body mesh the baseline saved (handles every baseline's
coordinate convention without special cases).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, Optional

import numpy as np
import torch

from ..geometry.proximity import BodySDF
from .keypoints import COCO_WEIGHTS, smplx_to_coco
from .silhouette import barycentric_samples, downsample_mask, soft_iou_loss, splat_silhouette

# SMPLify angle prior on body_pose (63-d, no global): left/right elbow y, left/right knee x
ANGLE_IDX = [52, 55, 9, 12]
ANGLE_SIGN = [1.0, -1.0, -1.0, -1.0]


@dataclass
class RefineConfig:
    stage1_iters: int = 100
    stage2_iters: int = 300
    lr: float = 0.01
    w_kp: float = 1.0
    w_sil: float = 1.0
    w_inside: float = 100.0
    w_init: float = 5.0
    w_angle: float = 1.0
    w_beta: float = 0.01
    gmof_sigma_px: float = 20.0
    kp_conf_thresh: float = 0.3
    sil_res: int = 96
    inside_margin: float = 0.005
    inside_refresh: int = 25
    optimise_betas: bool = True
    optimise_hands: bool = False
    log_every: int = 50


@dataclass
class FrameTransform:
    s: float = 1.0
    R: np.ndarray = field(default_factory=lambda: np.eye(3))
    t: np.ndarray = field(default_factory=lambda: np.zeros(3))

    def apply_t(self, X: torch.Tensor) -> torch.Tensor:
        R = torch.as_tensor(self.R, dtype=X.dtype, device=X.device)
        t = torch.as_tensor(self.t, dtype=X.dtype, device=X.device)
        return self.s * X @ R.T + t

    def apply(self, X: np.ndarray) -> np.ndarray:
        return self.s * X @ self.R.T + self.t

    def inverse(self, X: np.ndarray) -> np.ndarray:
        return ((X - self.t) @ self.R) / self.s


def gmof(r2: torch.Tensor, sigma: float) -> torch.Tensor:
    """Geman-McClure robust error on squared residuals."""
    s2 = sigma ** 2
    return s2 * r2 / (s2 + r2)


def frame_from_saved_body(body_model, params: Dict, saved_body_V: Optional[np.ndarray]) -> FrameTransform:
    from ..eval.align import procrustes

    if saved_body_V is None:
        return FrameTransform()
    with torch.no_grad():
        V = body_model(params).vertices[0].cpu().numpy()
    if V.shape != saved_body_V.shape:
        return FrameTransform()
    s, R, t = procrustes(V, saved_body_V, scale=True)
    return FrameTransform(s, R, t)


def refine_fit(body_model, init_params: Dict, camera, cloth_V: np.ndarray, cloth_F: np.ndarray,
               mask: Optional[np.ndarray] = None, keypoints: Optional[np.ndarray] = None,
               frame: Optional[FrameTransform] = None, cfg: RefineConfig = RefineConfig(),
               device: str = "cpu", log=print):
    """Returns (refined params dict of numpy arrays, history dict)."""
    from ..body.model import to_tensor_params

    frame = frame or FrameTransform()
    p0 = to_tensor_params(init_params, device=device, n_betas=getattr(body_model, "n_betas", 10),
                          n_expr=getattr(body_model, "n_expr", 10))
    p = {k: v.clone().detach() for k, v in p0.items()}
    free_stage1 = ["global_orient", "transl"]
    free_stage2 = ["global_orient", "transl", "body_pose"] + (["betas"] if cfg.optimise_betas else []) + \
        (["left_hand_pose", "right_hand_pose"] if cfg.optimise_hands else [])

    faces = body_model.faces
    sf, sbc = barycentric_samples(faces, 1)
    sf, sbc = sf.to(device), sbc.to(device)
    gt_sil = downsample_mask(mask, cfg.sil_res).to(device) if mask is not None else None
    kp = conf = None
    if keypoints is not None:
        kp = torch.as_tensor(keypoints[:, :2], device=device)
        conf = torch.as_tensor(keypoints[:, 2], device=device)
        conf = conf * (conf > cfg.kp_conf_thresh) * torch.as_tensor(COCO_WEIGHTS, device=device)
    cloth_sdf = BodySDF(cloth_V, cloth_F)
    hist = {"loss": [], "time_s": 0.0}
    t0 = time.time()

    def run_stage(names, iters):
        for k in p:
            p[k].requires_grad_(k in names)
        opt = torch.optim.Adam([p[k] for k in names], lr=cfg.lr)
        targets = None
        for it in range(iters):
            out = body_model(p)
            V = frame.apply_t(out.vertices[0])
            J = frame.apply_t(out.joints[0])
            loss = torch.zeros((), device=device)
            terms = {}
            if kp is not None and cfg.w_kp > 0:
                pts = smplx_to_coco(J[None], V[None])[0]
                r2 = ((camera.project(pts) - kp) ** 2).sum(-1)
                terms["kp"] = (conf * gmof(r2, cfg.gmof_sigma_px)).sum() / conf.sum().clamp_min(1e-6) / cfg.gmof_sigma_px ** 2
            if gt_sil is not None and cfg.w_sil > 0:
                P = (V[sf] * sbc[..., None]).sum(1)
                uv = camera.project(P)
                terms["sil"] = soft_iou_loss(splat_silhouette(uv, mask.shape[0], mask.shape[1], cfg.sil_res), gt_sil)
            if cfg.w_inside > 0:
                if targets is None or it % cfg.inside_refresh == 0:
                    Vn = V.detach().cpu().numpy()
                    sdf, cp, d = cloth_sdf.query(Vn)
                    out_mask = sdf > -cfg.inside_margin
                    tgt = cp - cfg.inside_margin * d  # just inside the cloth surface
                    targets = (torch.as_tensor(out_mask, device=device),
                               torch.as_tensor(tgt, dtype=V.dtype, device=device))
                m, tgt = targets
                terms["inside"] = ((V[m] - tgt[m]) ** 2).sum(-1).mean() if m.any() else torch.zeros((), device=device)
            terms["init"] = ((p["body_pose"] - p0["body_pose"]) ** 2).sum()
            bp = p["body_pose"][0]
            if bp.shape[0] > max(ANGLE_IDX):  # only for SMPL-X sized body_pose
                terms["angle"] = sum(torch.exp(bp[i] * s) ** 2 for i, s in zip(ANGLE_IDX, ANGLE_SIGN))
            terms["beta"] = (p["betas"] ** 2).sum()
            w = {"kp": cfg.w_kp, "sil": cfg.w_sil, "inside": cfg.w_inside, "init": cfg.w_init,
                 "angle": cfg.w_angle * 1e-3, "beta": cfg.w_beta}
            loss = sum(w[k] * v for k, v in terms.items() if w[k] > 0)
            opt.zero_grad()
            loss.backward()
            opt.step()
            hist["loss"].append(float(loss.detach()))
            if cfg.log_every and it % cfg.log_every == 0:
                log(f"  refine it {it:4d} " + " ".join(f"{k}={float(v):.4f}" for k, v in terms.items()))

    run_stage(free_stage1, cfg.stage1_iters)
    run_stage(free_stage2, cfg.stage2_iters)
    hist["time_s"] = time.time() - t0
    return {k: v.detach().cpu().numpy() for k, v in p.items()}, hist
