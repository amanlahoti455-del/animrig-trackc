#!/usr/bin/env python
"""Run one ablation config over the 4D-Dress Track C split. Resumable.

  python scripts/run_benchmark.py --config configs/C3_robust_transfer.yaml \
      [--shard 0/2] [--limit 5] [key.sub=value ...]

For every sample it writes  outputs/<config name>/<sample id>/
    metrics.json            (written last, atomically -> presence == finished)
    source.obj, <bin>.obj   (re-posed meshes, if save_meshes)
    weights.npy             (skinning weights, if save_weights)
Samples that already have metrics.json are skipped, so a crash or a dropped
SSH session only loses the sample in progress.
"""
import argparse
import json
import os
import sys
import time
import traceback

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from animrig.data import cape as C  # noqa: E402
from animrig.data import fourddress as D  # noqa: E402
from animrig.data.baselines import load_econ, load_generic, save_mesh  # noqa: E402
from animrig.data.split import read_split, shard, take_ref  # noqa: E402
from animrig.eval.evaluate import evaluate_sample  # noqa: E402
from animrig.pipeline import TargetSpec, run_pipeline  # noqa: E402
from animrig.utils.compute import cap_gpu_memory, measure, write_json  # noqa: E402
from animrig.utils.config import load_config  # noqa: E402


class BodyBank:
    """One SMPL-X layer per gender (GT fits may be gendered; predictions use neutral)."""

    def __init__(self, model_dir, device, n_betas=10):
        self.model_dir, self.device, self.n_betas, self.cache = model_dir, device, n_betas, {}

    def __call__(self, gender="neutral"):
        from animrig.body.model import SMPLXBody

        if gender not in self.cache:
            self.cache[gender] = SMPLXBody(self.model_dir, gender=gender, n_betas=self.n_betas, device=self.device)
        return self.cache[gender]


def gt_gender(take):
    p = os.path.join(take.path, "basic_info.pkl")
    if os.path.exists(p):
        info = D.load_pickle(p)
        g = str(info.get("gender", "neutral")).lower() if isinstance(info, dict) else "neutral"
        return g if g in ("male", "female", "neutral") else "neutral"
    return "neutral"


def load_recon(cfg, sample_id):
    b = cfg["baseline"]
    if b["type"] == "econ":
        return load_econ(b["out_dir"], sample_id)
    return load_generic(b["mesh_pattern"].format(id=sample_id), b["params_pattern"].format(id=sample_id), sample_id)


def build_camera(cfg, recon, mask):
    from animrig.fit.camera import calibrate_ortho_from_mask

    if mask is None:
        return None
    if cfg.get("camera", "ortho_from_mask") == "ortho_from_mask":
        return calibrate_ortho_from_mask(recon.vertices, mask, flip_y=cfg.get("flip_y", True))
    raise ValueError(cfg["camera"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("overrides", nargs="*")
    a = ap.parse_args()
    cfg = load_config(a.config, a.overrides)

    import torch

    device = a.device if torch.cuda.is_available() else "cpu"
    total_gb = cap_gpu_memory(cfg.get("vram_cap_gb", 16))
    print(f"[{cfg['name']}] device={device} gpu_total={total_gb:.1f}GB cap={cfg.get('vram_cap_gb', 16)}GB")

    si, sc = map(int, a.shard.split("/"))
    samples = shard(read_split(cfg["split"]), si, sc)
    if a.limit:
        samples = samples[: a.limit]
    out_root = os.path.join(cfg.get("output_root", "outputs"), cfg["name"])
    os.makedirs(out_root, exist_ok=True)
    with open(os.path.join(out_root, "config_resolved.json"), "w") as f:
        json.dump(cfg, f, indent=2)

    dataset = cfg.get("dataset", "fourddress")
    cape_tris = C.load_smpl_tris(cfg["data_root"]) if dataset == "cape" else None
    cape_genders = C.load_genders(cfg["data_root"]) if dataset == "cape" else None

    bodies = BodyBank(cfg["smplx_dir"], device)
    kp_dir = cfg.get("keypoints_dir")
    inputs_dir = cfg.get("inputs_dir")
    n_done = n_fail = 0
    for s in samples:
        odir = os.path.join(out_root, s.id)
        if os.path.exists(os.path.join(odir, "metrics.json")):
            continue
        os.makedirs(odir, exist_ok=True)
        t0 = time.time()
        try:
            take = take_ref(cfg["data_root"], s, dataset=dataset)
            recon = load_recon(cfg, s.id)
            mask = keypoints = camera = None
            refine_on = cfg.get("refine", {}).get("enabled", False)
            if refine_on:
                from animrig.fit.masks import get_mask

                if dataset == "cape":
                    mpath = os.path.join(inputs_dir, "masks", s.id + ".png") if inputs_dir else None
                else:
                    mpath = D.mask_path(take, s.src_frame, s.camera)
                if mpath and os.path.exists(mpath):
                    mask = get_mask("dataset", path=mpath)
                else:
                    print(f"[warn] mask missing for {s.id}: {mpath}", flush=True)
                if kp_dir and os.path.exists(os.path.join(kp_dir, s.id + ".npy")):
                    keypoints = np.load(os.path.join(kp_dir, s.id + ".npy"))
                elif cfg.get("refine", {}).get("w_kp", 1.0) > 0:
                    print(f"[warn] keypoints missing for {s.id} in {kp_dir}; refining without keypoints", flush=True)
                camera = build_camera(cfg, recon, mask)

            if dataset == "cape":
                gt_src_params = C.load_smplx(take, s.src_frame)
                targets = [TargetSpec(n, C.load_smplx(take, f)) for n, f in s.targets]
                gender = C.subject_gender(cfg["data_root"], take.subject, cape_genders)
                src_frame = C.load_frame(take, s.src_frame, tris=cape_tris)
            else:
                gt_src_params = D.load_smplx(take, s.src_frame)
                targets = [TargetSpec(n, D.load_smplx(take, f)) for n, f in s.targets]
                gender = gt_gender(take)
                src_frame = D.load_frame(take, s.src_frame, with_labels=False)

            record = {"sample": s.id, "config": cfg["name"]}
            with measure(record):
                res = run_pipeline(cfg, bodies("neutral"), recon, targets, camera=camera, mask=mask,
                                   keypoints=keypoints, gt_src_params=gt_src_params, device=device,
                                   log=lambda m: None)

            # ---- ground truth ------------------------------------------------------
            gb = bodies(gender)
            import torch as _t

            with _t.no_grad():
                gJ_src = gb(gt_src_params).joints[0].cpu().numpy()
            gt_targets = {}
            for n, f in s.targets:
                fr = C.load_frame(take, f, tris=cape_tris) if dataset == "cape" else D.load_frame(take, f, with_labels=False)
                with _t.no_grad():
                    gJ = gb(fr.smplx).joints[0].cpu().numpy()
                gt_targets[n] = (fr.vertices, fr.faces, gJ)
            m = evaluate_sample(res, bodies("neutral").faces, (src_frame.vertices, src_frame.faces), gJ_src,
                                gt_targets, cfg.get("eval", {}))
            record.update(m)

            if cfg.get("save_meshes", True):
                save_mesh(os.path.join(odir, "source.obj"), res.cloth_V_native, res.faces)
                for n, t in res.targets.items():
                    save_mesh(os.path.join(odir, f"{n}.obj"), t["V"], res.faces)
            if cfg.get("save_weights", False):
                np.save(os.path.join(odir, "weights.npy"), res.weights.astype(np.float16))
            record["total_s"] = time.time() - t0
            write_json(os.path.join(odir, "metrics.json"), record)
            n_done += 1
            tg = record["targets"]
            msg = " ".join(f"{k}:ch={v['chamfer_cm']:.2f}" for k, v in tg.items())
            print(f"[ok] {s.id} {record['total_s']:.1f}s vram={record['compute']['peak_vram_gb']:.2f}GB {msg}", flush=True)
        except Exception as e:
            n_fail += 1
            with open(os.path.join(odir, "error.txt"), "w") as f:
                f.write(traceback.format_exc())
            print(f"[fail] {s.id}: {e!r}", flush=True)
    print(f"done={n_done} failed={n_fail} -> {out_root}")


if __name__ == "__main__":
    main()
