#!/usr/bin/env python
"""Render side-by-side continuous motion comparison GIFs (e.g. C1 vs. C4_absolute).

Supports:
  1. Real continuous CAPE mocap trajectories (`--cape_seq /path/to/CAPE/sequences/<subj>/<seq>`), optionally showing GT scan frames alongside reconstructions.
  2. Smooth cyclic relative-pose trajectories (`--wild_cycle`) interpolating smoothly through `stride_walk -> twist_squat -> arm_reach -> rest`.

Optionally exports the primary (`--configs` last entry) animated rigged asset as a `.glb` via `--out_glb`.
"""
import argparse
import os
import sys

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from animrig.body.model import SMPLXBody  # noqa: E402
from animrig.data import cape as C  # noqa: E402
from animrig.data.baselines import load_econ  # noqa: E402
from animrig.eval.metrics import penetration_rate, stretched_triangles  # noqa: E402
from animrig.fit.camera import calibrate_ortho_from_mask  # noqa: E402
from animrig.fit.masks import load_mask  # noqa: E402
from animrig.fit.refine import frame_from_saved_body  # noqa: E402
from animrig.pipeline import TargetSpec, run_pipeline  # noqa: E402
from animrig.skinning.transfer import transfer  # noqa: E402
from animrig.utils.config import load_config  # noqa: E402
from animrig.utils.glb import export_rigged_glb  # noqa: E402


def _make_wild_cycle_targets(base_smplx: dict, n_frames: int = 28) -> list[TargetSpec]:
    """Build a smooth closed cosine-eased cycle across rest -> walk -> squat -> reach -> rest."""
    base_bp = np.asarray(base_smplx["body_pose"], dtype=np.float32).reshape(21, 3)
    keyframes = [
        ("rest", {}),
        ("stride_walk", {0: [-0.38, 0.0, 0.04], 3: [0.45, 0.0, 0.0], 1: [0.28, 0.0, -0.04], 4: [0.25, 0.0, 0.0], 2: [0.05, 0.20, 0.0], 5: [0.0, 0.18, 0.0], 15: [0.10, 0.0, 0.05], 16: [-0.10, 0.0, -0.05]}),
        ("twist_squat", {0: [-0.40, 0.0, 0.08], 1: [-0.40, 0.0, -0.08], 3: [0.68, 0.0, 0.0], 4: [0.68, 0.0, 0.0], 2: [0.12, -0.25, 0.0], 5: [0.10, -0.25, 0.0], 15: [-0.15, 0.0, 0.15], 16: [-0.15, 0.0, -0.15]}),
        ("arm_reach", {15: [-0.22, 0.0, 0.42], 16: [-0.22, 0.0, -0.42], 17: [0.0, -0.22, 0.0], 18: [0.0, 0.22, 0.0], 5: [0.0, 0.20, 0.0], 0: [-0.18, 0.0, 0.04], 3: [0.22, 0.0, 0.0]}),
        ("rest", {}),
    ]

    def deltas_to_vec(deltas):
        v = np.zeros((21, 3), dtype=np.float32)
        for j, xyz in deltas.items():
            v[j] = np.asarray(xyz, dtype=np.float32)
        return v

    key_vecs = [deltas_to_vec(d) for _, d in keyframes]
    n_seg = len(keyframes) - 1
    out = []
    for i in range(n_frames):
        s = (i / n_frames) * n_seg
        k0 = min(int(s), n_seg - 1)
        alpha = 0.5 * (1.0 - np.cos(np.pi * (s - k0)))
        bp = (base_bp + (1.0 - alpha) * key_vecs[k0] + alpha * key_vecs[k0 + 1]).reshape(1, 63)
        p = {k: np.array(v, copy=True) for k, v in base_smplx.items()}
        p["body_pose"] = bp
        label = keyframes[k0][0] if (s - k0) < 0.5 else keyframes[k0 + 1][0]
        out.append(TargetSpec(f"f{i:03d}_{label}", p))
    return out


def _load_cape_seq_targets(seq_dir: str, cape_root: str, subj: str, seq: str, n_frames: int = 28):
    take = C.CapeTakeRef(cape_root, subj, seq)
    all_frames = C.list_frames(take)
    idxs = np.linspace(0, len(all_frames) - 1, n_frames, dtype=int)
    tris = C.load_smpl_tris(cape_root)
    targets = []
    gt_meshes = []
    for k, idx in enumerate(idxs):
        fr_id = all_frames[idx]
        fr = C.load_frame(take, fr_id, tris=tris)
        targets.append(TargetSpec(f"f{fr_id:06d}", fr.smplx))
        gt_meshes.append((fr.vertices, fr.faces))
    # Use frame 0 (or min pose norm) as gt_src_params
    norms = [np.linalg.norm(C.load_smplx(take, f)["body_pose"]) for f in all_frames[::max(1, len(all_frames) // 25)]]
    src_fr_candidates = all_frames[::max(1, len(all_frames) // 25)]
    gt_src = C.load_smplx(take, src_fr_candidates[int(np.argmin(norms))])
    return targets, gt_src, gt_meshes


def _load_font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    """Resolve a crisp Sans TrueType font across Windows, Linux, and matplotlib bundles."""
    candidates = []
    if bold:
        candidates += [
            r"C:\Windows\Fonts\segoeuib.ttf",
            r"C:\Windows\Fonts\arialbd.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        ]
    else:
        candidates += [
            r"C:\Windows\Fonts\segoeui.ttf",
            r"C:\Windows\Fonts\arial.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ]
    try:
        import matplotlib
        ttf_dir = os.path.join(os.path.dirname(matplotlib.__file__), "mpl-data", "fonts", "ttf")
        candidates.append(os.path.join(ttf_dir, "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"))
    except Exception:
        pass
    for path in candidates:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                continue
    return ImageFont.load_default()


def _label_tile(
    rgb: np.ndarray,
    top_text: str,
    bot_text: str = "",
    bot_color: tuple[int, int, int] = (55, 65, 81),
    header_bg: tuple[int, int, int] = (238, 243, 250),
) -> np.ndarray:
    """Frame a rendered panel with crisp centered header and footer bars."""
    img = Image.fromarray(rgb)
    h, w = img.height, img.width
    pad_top = max(36, int(round(w * 0.095)))
    pad_bot = max(30, int(round(w * 0.08)))
    canvas = Image.new("RGB", (w, h + pad_top + pad_bot), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    draw.rectangle([0, 0, w - 1, pad_top - 1], fill=header_bg)
    canvas.paste(img, (0, pad_top))
    draw.line([0, pad_top - 1, w - 1, pad_top - 1], fill=(210, 218, 230), width=1)
    if bot_text:
        draw.rectangle([0, h + pad_top, w - 1, h + pad_top + pad_bot - 1], fill=(249, 250, 252))
        draw.line([0, h + pad_top, w - 1, h + pad_top], fill=(224, 229, 236), width=1)

    font_top = _load_font(max(14, int(round(w * 0.044))), bold=True)
    font_bot = _load_font(max(12, int(round(w * 0.036))), bold=False)

    tb = draw.textbbox((0, 0), top_text, font=font_top)
    tw, th = tb[2] - tb[0], tb[3] - tb[1]
    draw.text(((w - tw) / 2, (pad_top - th) / 2 - tb[1]), top_text, fill=(22, 52, 92), font=font_top)

    if bot_text:
        bb = draw.textbbox((0, 0), bot_text, font=font_bot)
        bw, bh = bb[2] - bb[0], bb[3] - bb[1]
        draw.text(((w - bw) / 2, h + pad_top + (pad_bot - bh) / 2 - bb[1]), bot_text, fill=bot_color, font=font_bot)
    draw.rectangle([0, 0, w - 1, h + pad_top + pad_bot - 1], outline=(218, 224, 232), width=1)
    return np.asarray(canvas)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", default=["C1_knn_baseline", "C4_absolute"])
    ap.add_argument("--labels", nargs="+", default=None)
    ap.add_argument("--econ_out", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--smplx_dir", required=True)
    ap.add_argument("--image", default=None, help="Optional input image for left panel & C2 refinement")
    ap.add_argument("--mask", default=None, help="Optional mask PNG for C2 refinement")
    ap.add_argument("--keypoints", default=None, help="Optional ViTPose .npy for C2 refinement")
    ap.add_argument("--cape_root", default=None)
    ap.add_argument("--cape_seq", default=None, help="subject/sequence inside CAPE (uses real mocap frames + GT panel)")
    ap.add_argument("--n_frames", type=int, default=24)
    ap.add_argument("--size", type=int, default=320)
    ap.add_argument("--yaw", type=float, default=15.0)
    ap.add_argument("--fps", type=float, default=10.0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--disable_refine", action="store_true", help="Skip Stage-2 Adam refine for fast CPU demo")
    ap.add_argument("--out_gif", required=True)
    ap.add_argument("--out_glb", default=None)
    a = ap.parse_args()

    device = a.device if torch.cuda.is_available() else "cpu"
    body = SMPLXBody(a.smplx_dir, gender="neutral", n_betas=10, device=device)
    recon = load_econ(a.econ_out, a.name)

    mask = load_mask(a.mask) if a.mask and os.path.exists(a.mask) else None
    kp = np.load(a.keypoints) if a.keypoints and os.path.exists(a.keypoints) else None
    camera = calibrate_ortho_from_mask(recon.vertices, mask, flip_y=True) if mask is not None else None

    gt_meshes = None
    gt_src_params = None
    if a.cape_seq and a.cape_root:
        subj, seq = a.cape_seq.split("/", 1)
        targets, gt_src_params, gt_meshes = _load_cape_seq_targets(
            os.path.join(a.cape_root, "sequences", subj, seq), a.cape_root, subj, seq, n_frames=a.n_frames
        )
    else:
        targets = _make_wild_cycle_targets(recon.smplx, n_frames=a.n_frames)
        gt_src_params = recon.smplx

    cfg_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "configs")
    labels = a.labels or a.configs
    results = {}
    frames_xfm = {}
    last_cfg = None
    for cfg_name in a.configs:
        cfg = load_config(os.path.join(cfg_dir, f"{cfg_name}.yaml"))
        if a.disable_refine or mask is None:
            cfg["refine"] = {"enabled": False}
        print(f"[gif] running {a.name} | {cfg_name} ({len(targets)} frames) on {device}...")
        res = run_pipeline(cfg, body, recon, targets, camera=camera, mask=mask, keypoints=kp,
                           gt_src_params=gt_src_params, device=device)
        results[cfg_name] = res
        frames_xfm[cfg_name] = frame_from_saved_body(body, recon.smplx, recon.body_vertices)
        last_cfg = cfg

    # Static left reference image if no GT 3D sequence
    left_img_rgb = None
    if gt_meshes is None and a.image and os.path.exists(a.image):
        im = Image.open(a.image).convert("RGB")
        im.thumbnail((a.size, a.size), Image.Resampling.LANCZOS)
        bg = Image.new("RGB", (a.size, a.size), (255, 255, 255))
        bg.paste(im, ((a.size - im.width) // 2, (a.size - im.height) // 2))
        left_img_rgb = np.asarray(bg)

    gif_frames = []
    for i, t in enumerate(targets):
        tiles = []
        phase = t.name.split("_", 1)[1] if "_" in t.name else t.name
        if gt_meshes is not None:
            gV, gF = gt_meshes[i]
            grgb, _ = C.render_frontal(gV, gF, size=a.size, yaw_deg=a.yaw)
            tiles.append(_label_tile(grgb, "GT CAPE Mocap", f"frame {i+1}/{len(targets)}"))
        elif left_img_rgb is not None:
            tiles.append(_label_tile(left_img_rgb, "Input Photo", f"pose: {phase} ({i+1}/{len(targets)})"))

        for cfg_name, lbl in zip(a.configs, labels):
            res = results[cfg_name]
            frm = frames_xfm[cfg_name]
            td = res.targets[t.name]
            V_cam = frm.apply(td["V"])
            rgb, _ = C.render_frontal(V_cam, res.faces, size=a.size, yaw_deg=a.yaw)
            pr = penetration_rate(td["V"], td["body_V"], body.faces)["pen_rate"] * 100.0
            st = stretched_triangles(res.cloth_V_native, td["V"], res.faces)["stretched_frac"] * 100.0
            bot_col = (18, 128, 60) if pr < 1.0 else ((178, 36, 36) if pr >= 5.0 else (55, 65, 81))
            hdr_bg = (232, 245, 237) if pr < 1.0 else (238, 243, 250)
            tiles.append(_label_tile(rgb, lbl, f"pen = {pr:.2f}%  |  str = {st:.2f}%", bot_color=bot_col, header_bg=hdr_bg))

        gif_frames.append(np.concatenate(tiles, axis=1))

    os.makedirs(os.path.dirname(a.out_gif) or ".", exist_ok=True)
    pil_frames = [
        Image.fromarray(f).quantize(colors=256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
        for f in gif_frames
    ]
    pil_frames[0].save(
        a.out_gif,
        save_all=True,
        append_images=pil_frames[1:],
        optimize=True,
        duration=max(20, int(round(1000.0 / a.fps))),
        loop=0,
    )
    print(f"Saved GIF -> {a.out_gif} ({os.path.getsize(a.out_gif)/1e6:.2f} MB, {len(gif_frames)} frames)")

    if a.out_glb:
        primary_cfg = a.configs[-1]
        res = results[primary_cfg]
        with torch.no_grad():
            bs = body(res.src_params)
            tcfg = dict(last_cfg.get("transfer", {"method": "knn", "k": 5}))
            method = tcfg.pop("method")
            tr = transfer(method, res.cloth_V_native, res.faces, res.body_src_V, np.asarray(body.faces),
                          np.asarray(body.lbs_weights, np.float64), **tcfg)
            po_src = torch.as_tensor(tr.interp @ bs.pose_offsets[0].detach().cpu().numpy(), dtype=torch.float32) if last_cfg.get("pose_correctives", True) else None
        pose_seq = [res.targets[t.name]["params"] for t in targets]
        glb_stats = export_rigged_glb(
            out_path=a.out_glb,
            cloth_V_native=res.cloth_V_native,
            faces=res.faces,
            weights=res.weights,
            body_model=body,
            src_params=res.src_params,
            A_src=bs.A[0],
            transl_src=bs.transl[0],
            scale_src=bs.scale[0],
            pose_off_src=po_src,
            pose_frames=pose_seq,
            fps=a.fps,
            colors=recon.colors,
            mesh_name=a.name,
            clip_name=f"{a.name}_{primary_cfg}",
        )
        print(f"Saved animated rigged GLB -> {a.out_glb} | {glb_stats}")


if __name__ == "__main__":
    main()
