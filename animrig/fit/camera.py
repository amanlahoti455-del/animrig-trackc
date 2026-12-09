"""Cameras used by the fit refinement (torch, differentiable)."""
from __future__ import annotations

import numpy as np
import torch


class PerspectiveCamera:
    """x_img = K (R X + t) / z. K (3,3), R (3,3), t (3,)."""

    def __init__(self, K, R=None, t=None, height=None, width=None):
        self.K = torch.as_tensor(np.asarray(K), dtype=torch.float32)
        self.R = torch.eye(3) if R is None else torch.as_tensor(np.asarray(R), dtype=torch.float32)
        self.t = torch.zeros(3) if t is None else torch.as_tensor(np.asarray(t), dtype=torch.float32).reshape(3)
        self.H, self.W = height, width

    def to_cam(self, X):
        return X @ self.R.T.to(X) + self.t.to(X)

    def project(self, X: torch.Tensor) -> torch.Tensor:
        Xc = self.to_cam(X)
        z = Xc[..., 2:3].clamp_min(1e-4)
        uv = (Xc[..., :2] / z) * torch.stack([self.K[0, 0], self.K[1, 1]]).to(X) + torch.stack([self.K[0, 2], self.K[1, 2]]).to(X)
        return uv


class OrthographicCamera:
    """u = s * x + tx,  v = sy * s * y + ty  (sy = -1 when image y points down and world y up)."""

    def __init__(self, s: float, tx: float, ty: float, flip_y: bool = True, height=None, width=None):
        self.s, self.tx, self.ty, self.flip_y = float(s), float(tx), float(ty), flip_y
        self.H, self.W = height, width

    def project(self, X: torch.Tensor) -> torch.Tensor:
        sy = -1.0 if self.flip_y else 1.0
        return torch.stack([self.s * X[..., 0] + self.tx, sy * self.s * X[..., 1] + self.ty], -1)


def calibrate_ortho_from_mask(V: np.ndarray, mask: np.ndarray, flip_y: bool = True) -> OrthographicCamera:
    """Fit an orthographic camera so the projected bounding box of V matches the mask's.

    Robust to whatever normalisation the baseline used for its output mesh: only
    assumes the mesh is viewed along -z / +z (true for ECON, PIFu-style methods).
    """
    ys, xs = np.nonzero(mask > 0)
    u0, u1, v0, v1 = xs.min(), xs.max(), ys.min(), ys.max()
    x0, x1 = V[:, 0].min(), V[:, 0].max()
    y0, y1 = V[:, 1].min(), V[:, 1].max()
    s = 0.5 * ((u1 - u0) / max(x1 - x0, 1e-9) + (v1 - v0) / max(y1 - y0, 1e-9))
    tx = 0.5 * (u0 + u1) - s * 0.5 * (x0 + x1)
    if flip_y:
        ty = 0.5 * (v0 + v1) + s * 0.5 * (y0 + y1)
    else:
        ty = 0.5 * (v0 + v1) - s * 0.5 * (y0 + y1)
    return OrthographicCamera(s, tx, ty, flip_y, mask.shape[0], mask.shape[1])
