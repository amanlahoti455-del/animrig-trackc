#!/usr/bin/env python
"""Evaluate in-the-wild real images (without 3D GT; spec Sec. 1.5).

Runs selected ablations across each image (ECON baseline + cached mask + ViTPose
keypoints) and re-poses into 3 standardized relative unseen poses (stride_walk,
twist_squat, arm_reach), logging:
  - Source 2D fit fidelity: silhouette IoU & 2D keypoint reprojection error (px)
  - Target rig quality: penetration rate / max depth, stretched triangles, p99 edge
    ratio, relative volume change, and reliable-vertex fraction
  - Upright side-by-side multi-pose visual comparison PNGs (Input | ECON | C1 | C3 | C4 | C4_abs)
"""
import argparse
import csv
import glob
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from animrig.body.model import SMPLXBody  # noqa: E402
from animrig.data import cape as C  # noqa: E402
from animrig.data.baselines import load_econ, save_mesh  # noqa: E402
from animrig.eval.metrics import (  # noqa: E402
    keypoint_reprojection_error,
    penetration_rate,
    silhouette_iou,
    stretched_triangles,
    volume_change,
)
from animrig.fit.camera import calibrate_ortho_from_mask  # noqa: E402
from animrig.fit.keypoints import smplx_to_coco  # noqa: E402
from animrig.fit.masks import load_mask  # noqa: E402
from animrig.fit.refine import frame_from_saved_body  # noqa: E402
from animrig.pipeline import TargetSpec, run_pipeline  # noqa: E402
from animrig.utils.compute import cap_gpu_memory, measure, write_json  # noqa: E402
from animrig.utils.config import load_config  # noqa: E402


def make_wild_targets(base_smplx: dict) -> list[TargetSpec]:
    """Build 3 realistic unseen target poses relative to the source SMPL-X pose."""
    # SMPL-X body_pose (21, 3): 0=L_hip, 1=R_hip, 2=spine1, 3=L_knee, 4=R_knee,
    # 5=spine2, 15=L_shoulder, 16=R_shoulder, 17=L_elbow, 18=R_elbow
    base_bp = np.asarray(base_smplx["body_pose"], dtype=np.float32).reshape(21, 3)

    def pose_vec(deltas):
        bp = base_bp.copy()
        for j, xyz in deltas.items():
            bp[j] = bp[j] + np.asarray(xyz, dtype=np.float32)
        return bp.reshape(1, 63)

    specs = [
        ("stride_walk", {0: [-0.38, 0.0, 0.04], 3: [0.45, 0.0, 0.0], 1: [0.28, 0.0, -0.04], 4: [0.25, 0.0, 0.0], 2: [0.05, 0.20, 0.0], 5: [0.0, 0.18, 0.0], 15: [0.10, 0.0, 0.05], 16: [-0.10, 0.0, -0.05]}),
        ("twist_squat", {0: [-0.40, 0.0, 0.08], 1: [-0.40, 0.0, -0.08], 3: [0.68, 0.0, 0.0], 4: [0.68, 0.0, 0.0], 2: [0.12, -0.25, 0.0], 5: [0.10, -0.25, 0.0], 15: [-0.15, 0.0, 0.15], 16: [-0.15, 0.0, -0.15]}),
        ("arm_reach",   {15: [-0.22, 0.0, 0.42], 16: [-0.22, 0.0, -0.42], 17: [0.0, -0.22, 0.0], 18: [0.0, 0.22, 0.0], 5: [0.0, 0.20, 0.0], 0: [-0.18, 0.0, 0.04], 3: [0.22, 0.0, 0.0]}),
    ]
    out = []
    for name, deltas in specs:
        p = {k: np.array(v, copy=True) for k, v in base_smplx.items()}
        p["body_pose"] = pose_vec(deltas)
        out.append(TargetSpec(name, p))
    return out


def rasterize_mesh_mask(V_2d: np.ndarray, F: np.ndarray, h: int, w: int) -> np.ndarray:
    """Fast orthographic silhouette rasterization in image coordinates (u, v)."""
    m = np.zeros((h, w), dtype=np.uint8)
    for i0, i1, i2 in F:
        x0, y0 = V_2d[i0]
        x1, y1 = V_2d[i1]
        x2, y2 = V_2d[i2]
        bx0 = max(0, int(np.floor(min(x0, x1, x2))))
        bx1 = min(w - 1, int(np.ceil(max(x0, x1, x2))))
        by0 = max(0, int(np.floor(min(y0, y1, y2))))
        by1 = min(h - 1, int(np.ceil(max(y0, y1, y2))))
        if bx1 < bx0 or by1 < by0:
            continue
        area = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0)
        if abs(area) < 1e-6:
            continue
        xs = np.arange(bx0, bx1 + 1, dtype=np.float64)[None, :]
        ys = np.arange(by0, by1 + 1, dtype=np.float64)[:, None]
        w0 = ((x1 - x2) * (ys - y2) - (y1 - y2) * (xs - x2)) / (-area)
        w1 = ((x2 - x0) * (ys - y0) - (y2 - y0) * (xs - x0)) / (-area)
        w2 = 1.0 - w0 - w1
        m[by0:by1 + 1, bx0:bx1 + 1] |= ((w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)).astype(np.uint8)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", required=True, help="Folder with images/ and masks/")
    ap.add_argument("--keypoints", required=True, help="Folder with ViTPose *.npy")
    ap.add_argument("--econ_out", required=True, help="ECON -out_dir")
    ap.add_argument("--smplx_dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--configs", nargs="+", default=["C1_knn_baseline", "C3_robust_transfer", "C4_full", "C4_absolute"])
    ap.add_argument("--fig_configs", nargs="+", default=None, help="Subset of configs to show in PNG grids")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    device = a.device if torch.cuda.is_available() else "cpu"
    cap_gpu_memory(16)
    body_model = SMPLXBody(a.smplx_dir, gender="neutral", n_betas=10, device=device)

    img_paths = sorted(glob.glob(os.path.join(a.inputs, "images", "*.*")))
    assert img_paths, f"No images found under {a.inputs}/images"
    os.makedirs(a.out, exist_ok=True)
    fig_dir = os.path.join(a.out, "figures")
    os.makedirs(fig_dir, exist_ok=True)

    rows = []
    cfg_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "configs")
    for img_p in img_paths:
        sid = os.path.splitext(os.path.basename(img_p))[0]
        rgb = np.asarray(Image.open(img_p).convert("RGB"))
        mpath = os.path.join(a.inputs, "masks", sid + ".png")
        kpath = os.path.join(a.keypoints, sid + ".npy")
        mask = load_mask(mpath)
        kp = np.load(kpath)
        recon = load_econ(a.econ_out, sid)
        camera = calibrate_ortho_from_mask(recon.vertices, mask, flip_y=True)
        targets = make_wild_targets(recon.smplx)

        per_cfg_res = {}
        per_cfg_frame = {}
        for cfg_name in a.configs:
            cfg = load_config(os.path.join(cfg_dir, f"{cfg_name}.yaml"))
            odir = os.path.join(a.out, "outputs", cfg_name, sid)
            os.makedirs(odir, exist_ok=True)
            rec = {"sample": sid, "config": cfg_name}
            with measure(rec):
                res = run_pipeline(
                    cfg, body_model, recon, targets, camera=camera, mask=mask,
                    keypoints=kp, gt_src_params=recon.smplx, device=device, log=lambda m: None,
                )
            frame = frame_from_saved_body(body_model, recon.smplx, recon.body_vertices)
            per_cfg_res[cfg_name] = res
            per_cfg_frame[cfg_name] = frame

            # Source 2D evaluation: body silhouette IoU + ViTPose reprojection error
            body_cam = frame.apply(res.body_src_V)
            j_cam = frame.apply(res.body_src_J)
            with torch.no_grad():
                proj_b = camera.project(torch.as_tensor(body_cam, dtype=torch.float32)).numpy()
                kp3d = smplx_to_coco(torch.as_tensor(j_cam[None], dtype=torch.float32),
                                     torch.as_tensor(body_cam[None], dtype=torch.float32))[0]
                proj_kp = camera.project(kp3d).numpy()
            sil_pred = rasterize_mesh_mask(proj_b, body_model.faces, rgb.shape[0], rgb.shape[1])
            body_iou = silhouette_iou(sil_pred, mask)
            conf_valid = np.where(kp[:, 2] > 0.3, kp[:, 2], 0.0)
            kp_err = keypoint_reprojection_error(proj_kp, kp[:, :2], conf_valid)

            save_mesh(os.path.join(odir, "source_upright.obj"), frame.apply(res.cloth_V_native), res.faces)
            pose_metrics = {}
            for pname, t in res.targets.items():
                pr = penetration_rate(t["V"], t["body_V"], body_model.faces)
                st = stretched_triangles(res.cloth_V_native, t["V"], res.faces)
                vc = volume_change(res.cloth_V_native, t["V"], res.faces)
                pm = {**pr, **st, **vc}
                pose_metrics[pname] = pm
                save_mesh(os.path.join(odir, f"{pname}_upright.obj"), frame.apply(t["V"]), res.faces)
                rows.append({
                    "sample": sid, "config": cfg_name, "pose": pname,
                    "body_sil_iou": body_iou, "kp_err_px": kp_err,
                    "frac_reliable": res.diagnostics.get("transfer", {}).get("frac_reliable", 1.0),
                    "pen_rate": pr["pen_rate"], "pen_depth_max_cm": pr["pen_depth_max_cm"],
                    "stretched_frac": st["stretched_frac"], "edge_ratio_p99": st["edge_ratio_p99"],
                    "volume_change_rel": vc["volume_change_rel"],
                    "peak_vram_gb": rec["compute"]["peak_vram_gb"], "wall_s": rec["compute"]["wall_s"],
                })
            rec["source_2d"] = {"body_sil_iou": body_iou, "kp_err_px": kp_err}
            rec["diagnostics"] = res.diagnostics
            rec["poses"] = pose_metrics
            write_json(os.path.join(odir, "metrics.json"), rec)
            print(f"[wild ok] {sid} | {cfg_name} | IoU={body_iou:.3f} | kp={kp_err:.1f}px | pen={np.mean([v['pen_rate']*100 for v in pose_metrics.values()]):.2f}% | str={np.mean([v['stretched_frac']*100 for v in pose_metrics.values()]):.2f}%")

        # Render upright comparison grid: rows = poses, cols = Input | ECON src | fig_configs
        fig_cfgs = [c for c in (a.fig_configs or a.configs) if c in per_cfg_res]
        pose_names = [t.name for t in targets]
        cols = 2 + len(fig_cfgs)
        fig, axes = plt.subplots(len(pose_names), cols, figsize=(2.9 * cols, 3.3 * len(pose_names)))
        econ_rgb, _ = C.render_frontal(recon.vertices, recon.faces, size=384, yaw_deg=0.0)
        for r_idx, pname in enumerate(pose_names):
            axes[r_idx, 0].imshow(rgb)
            axes[r_idx, 0].set_title("Input Photo" if r_idx == 0 else pname)
            axes[r_idx, 0].axis("off")
            axes[r_idx, 1].imshow(econ_rgb)
            axes[r_idx, 1].set_title("ECON Source" if r_idx == 0 else "Source Mesh")
            axes[r_idx, 1].axis("off")
            for c_idx, cfg_name in enumerate(fig_cfgs):
                res = per_cfg_res[cfg_name]
                frm = per_cfg_frame[cfg_name]
                V_cam = frm.apply(res.targets[pname]["V"])
                pr_v = penetration_rate(res.targets[pname]["V"], res.targets[pname]["body_V"], body_model.faces)["pen_rate"] * 100
                st_v = stretched_triangles(res.cloth_V_native, res.targets[pname]["V"], res.faces)["stretched_frac"] * 100
                rnd, _ = C.render_frontal(V_cam, res.faces, size=384, yaw_deg=15.0)
                axes[r_idx, 2 + c_idx].imshow(rnd)
                hdr = f"{cfg_name}\n" if r_idx == 0 else ""
                axes[r_idx, 2 + c_idx].set_title(f"{hdr}pen={pr_v:.2f}% | str={st_v:.2f}%", fontsize=8.5)
                axes[r_idx, 2 + c_idx].axis("off")
        plt.tight_layout()
        out_png = os.path.join(fig_dir, f"{sid}_wild.png")
        plt.savefig(out_png, dpi=160, bbox_inches="tight")
        plt.close(fig)
        print("Saved wild figure:", out_png)

    # Aggregate wild summary CSV & Markdown per config
    agg = []
    for cfg_name in a.configs:
        sub = [r for r in rows if r["config"] == cfg_name]
        keys = ["body_sil_iou", "kp_err_px", "frac_reliable", "pen_rate", "pen_depth_max_cm",
                "stretched_frac", "edge_ratio_p99", "volume_change_rel", "peak_vram_gb", "wall_s"]
        agg.append({"config": cfg_name, "n_evals": len(sub), **{k: float(np.mean([x[k] for x in sub])) for k in keys}})

    for stem, rlist in [("wild_per_pose", rows), ("wild_summary", agg)]:
        ks = list(rlist[0].keys())
        with open(os.path.join(a.out, f"{stem}.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, ks)
            w.writeheader()
            w.writerows(rlist)
        with open(os.path.join(a.out, f"{stem}.md"), "w") as f:
            f.write("| " + " | ".join(ks) + " |\n|" + "---|" * len(ks) + "\n")
            for r in rlist:
                f.write("| " + " | ".join(f"{v:.4f}" if isinstance(v, float) else str(v) for v in r.values()) + " |\n")
    print("\n=== WILD PHOTO SUMMARY ===")
    print(open(os.path.join(a.out, "wild_summary.md")).read())


if __name__ == "__main__":
    main()
