"""Differentiable soft silhouettes.

Default backend "splat" needs nothing compiled: points sampled on the body
surface are splatted with Gaussian kernels on a low-resolution grid and turned
into an occupancy  o(p) = 1 - exp(-sum_k exp(-||p - u_k||^2 / (2 sigma^2))).
If PyTorch3D is installed, backend "pytorch3d" uses its SoftSilhouetteShader.
"""
from __future__ import annotations

import numpy as np
import torch


def barycentric_samples(F: np.ndarray, n_per_face: int = 1, seed: int = 0):
    rng = np.random.default_rng(seed)
    fid = np.repeat(np.arange(len(F)), n_per_face)
    u, v = rng.random(len(fid)), rng.random(len(fid))
    flip = u + v > 1
    u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
    bc = np.stack([1 - u - v, u, v], 1).astype(np.float32)
    return torch.as_tensor(F[fid]), torch.as_tensor(bc)


def splat_silhouette(uv: torch.Tensor, H: int, W: int, res: int = 96, sigma_px: float | None = None,
                     chunk: int = 4096) -> torch.Tensor:
    """uv (P,2) pixel coords in an HxW image -> soft occupancy (res_h, res_w)."""
    scale = res / max(H, W)
    rh, rw = int(round(H * scale)), int(round(W * scale))
    p = uv * scale
    sigma = sigma_px if sigma_px is not None else 0.7
    ys, xs = torch.meshgrid(torch.arange(rh, device=uv.device, dtype=uv.dtype) + 0.5,
                            torch.arange(rw, device=uv.device, dtype=uv.dtype) + 0.5, indexing="ij")
    grid = torch.stack([xs.reshape(-1), ys.reshape(-1)], 1)
    dens = []
    for s in range(0, grid.shape[0], chunk):
        d2 = torch.cdist(grid[s:s + chunk], p).pow(2)
        dens.append(torch.exp(-d2 / (2 * sigma ** 2)).sum(1))
    dens = torch.cat(dens)
    return (1 - torch.exp(-dens)).reshape(rh, rw)


def downsample_mask(mask: np.ndarray, res: int = 96) -> torch.Tensor:
    H, W = mask.shape
    scale = res / max(H, W)
    rh, rw = int(round(H * scale)), int(round(W * scale))
    t = torch.as_tensor(mask.astype(np.float32))[None, None]
    return torch.nn.functional.interpolate(t, size=(rh, rw), mode="area")[0, 0]


def soft_iou_loss(pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    inter = (pred * gt).sum()
    union = (pred + gt - pred * gt).sum().clamp_min(1e-6)
    return 1 - inter / union
