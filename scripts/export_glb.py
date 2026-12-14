#!/usr/bin/env python
"""Export an animation-ready clothed reconstruction as a rigged glTF 2.0 `.glb` asset.

Example:
  python scripts/export_glb.py --config configs/C4_absolute.yaml \
      --econ_out wild/econ --name wild_04_beige_hoodie \
      --smplx_dir /path/to/smplx --out results/rigged_assets/wild_04_rigged.glb
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np  # noqa: E402
import torch  # noqa: E402

from animrig.body.model import SMPLXBody  # noqa: E402
from animrig.data.baselines import load_econ, load_generic  # noqa: E402
from animrig.fit.camera import calibrate_ortho_from_mask  # noqa: E402
from animrig.fit.masks import load_mask  # noqa: E402
from animrig.pipeline import run_pipeline  # noqa: E402
from animrig.utils.config import load_config  # noqa: E402
from animrig.utils.glb import export_rigged_glb  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--econ_out", default=None, help="ECON -out_dir (if baseline.type == econ)")
    ap.add_argument("--mesh", default=None, help="Override mesh path (generic baseline)")
    ap.add_argument("--params", default=None, help="Override SMPL-X params path (generic baseline)")
    ap.add_argument("--name", required=True)
    ap.add_argument("--smplx_dir", required=True)
    ap.add_argument("--mask", default=None, help="Optional person mask PNG for refinement")
    ap.add_argument("--keypoints", default=None, help="Optional ViTPose .npy for refinement")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--fps", type=float, default=12.0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    cfg = load_config(a.config)
    device = a.device if torch.cuda.is_available() else "cpu"
    body = SMPLXBody(a.smplx_dir, gender="neutral", n_betas=10, device=device)
    if a.mesh and a.params:
        recon = load_generic(a.mesh, a.params, a.name)
    else:
        recon = load_econ(a.econ_out or cfg["baseline"]["out_dir"], a.name)

    mask = load_mask(a.mask) if a.mask and os.path.exists(a.mask) else None
    kp = np.load(a.keypoints) if a.keypoints and os.path.exists(a.keypoints) else None
    camera = calibrate_ortho_from_mask(recon.vertices, mask, flip_y=True) if mask is not None else None
    if mask is None and cfg.get("refine", {}).get("enabled", False):
        print("[export_glb] mask not provided; running without C2 refinement")
        cfg["refine"] = {"enabled": False}

    res = run_pipeline(cfg, body, recon, targets=[], camera=camera, mask=mask, keypoints=kp, device=device)
    with torch.no_grad():
        bs = body(res.src_params)
        from animrig.skinning.transfer import transfer
        tcfg = dict(cfg.get("transfer", {"method": "knn", "k": 5}))
        method = tcfg.pop("method")
        tr = transfer(method, res.cloth_V_native, res.faces, res.body_src_V, np.asarray(body.faces),
                      np.asarray(body.lbs_weights, np.float64), **tcfg)
        po_src = torch.as_tensor(tr.interp @ bs.pose_offsets[0].detach().cpu().numpy(), dtype=torch.float32) if cfg.get("pose_correctives", True) else None

    stats = export_rigged_glb(
        out_path=a.out,
        cloth_V_native=res.cloth_V_native,
        faces=res.faces,
        weights=res.weights,
        body_model=body,
        src_params=res.src_params,
        A_src=bs.A[0],
        transl_src=bs.transl[0],
        scale_src=bs.scale[0],
        pose_off_src=po_src,
        colors=recon.colors,
        fps=a.fps,
        mesh_name=a.name,
    )
    print(f"Exported rigged GLB -> {a.out} | {stats}")


if __name__ == "__main__":
    main()
