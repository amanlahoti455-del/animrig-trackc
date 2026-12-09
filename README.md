# animrig: one photo to an animation-ready 3D human (Problem Statement 1, Track C)

Given a single RGB image, `animrig` takes a clothed 3D reconstruction from an open-source baseline (ECON or LHM), binds it to a refined SMPL-X skeleton, and re-poses it to new poses without tearing, sticky limbs or cloth passing through the body. It evaluates the result against real 3D scans from **4D-Dress**: reconstruct from frame $t$, re-pose to frame $t'$, and compare with the scan of $t'$.

There is **no network training** in this project. Everything is pretrained inference plus per-image optimisation and geometry, so it fits the rubric's 16 GB limit.

```
image ─► [Stage 1] ECON / LHM ─► clothed mesh + SMPL-X fit
                                   │
                         [C2] fit refinement  (2D keypoints, silhouette, body-inside-cloth, priors)
                                   │
                         [C1|C3] skinning-weight transfer  (k-NN baseline | robust inpainting)
                                   │
                         re-pose  (LBS | [C5] dual quaternion)  with transferred pose correctives
                                   │
                         [C4] penetration fix + joint-region smoothing
                                   │
                         evaluation vs 4D-Dress scan of the target frame
```

The design and the maths are in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md). The metrics and protocol are in [docs/EVALUATION.md](docs/EVALUATION.md). Step-by-step server commands are in [docs/RUNBOOK.md](docs/RUNBOOK.md).

## Ablations (one config each)

| Config | What changes | Isolates |
|---|---|---|
| `C1_knn_baseline` | ECON avatarizer-style 5-NN weights + LBS (also gives the Stage 1 numbers) | Baseline |
| `C2_refined_fit` | + SMPL-X fit refinement | Fit quality |
| `A_robust_no_refine` | Robust transfer without refinement | C3 alone |
| `C3_robust_transfer` | + robust weight transfer with inpainting | **Main improvement** |
| `C4_full` | + penetration fix + joint smoothing | Final method |
| `C5_dqs` | C4 with dual quaternion skinning | Twist artefacts |
| `A_lhm_full` | C4 on LHM reconstructions | Second baseline |

## Quick start

```bash
# 1. environment (on the GPU server; see docs/RUNBOOK.md for SSH setup)
bash scripts/server/setup_env.sh          # conda env "trackc"
bash scripts/server/setup_env.sh econ     # ECON baseline (follow its install doc)
source scripts/server/env.sh              # sets DATA_ROOT, WORK, HF_HOME

# 2. tests (CPU, about 30 s, no SMPL-X licence needed)
pytest -q tests

# 3. data -> split -> inputs -> baseline -> keypoints
python scripts/make_split_4ddress.py --root $DATA_ROOT/4D-DRESS --n_takes 40
python scripts/prepare_inputs.py --root $DATA_ROOT/4D-DRESS --split splits/4ddress_trackC.txt --out $WORK/inputs --white_bg
bash scripts/run_baseline_econ.sh
python scripts/detect_keypoints.py --inputs $WORK/inputs --out $WORK/keypoints

# 4. all ablations in tmux (resumable), then tables
bash scripts/server/run_in_tmux.sh all bash scripts/server/run_all_ablations.sh
#   -> $WORK/results/trackC_targets.md, stage1_source.md
```

## Repository layout

```
animrig/
  body/       model.py (SMPL-X wrapper exposing LBS internals; ToyBody for tests), rotations.py
  skinning/   skinning.py (LBS, DQS, unpose/repose), transfer.py (k-NN, robust inpainting)
  fit/        refine.py (C2 optimiser), camera.py, keypoints.py (ViTPose, COCO<->SMPL-X), masks.py, silhouette.py
  geometry/   mesh_ops.py (Laplacians, normals, volume), proximity.py (closest point, body SDF), penetration.py (C4)
  eval/       align.py (Procrustes, ICP), metrics.py, evaluate.py (per-sample protocol)
  data/       fourddress.py, baselines.py (ECON/LHM readers), split.py
  utils/      config.py (YAML inheritance + overrides), compute.py (VRAM/time, 16 GB cap)
  pipeline.py end-to-end for one image
configs/      default.yaml + ablations
scripts/      make_split, prepare_inputs, run_baseline_{econ,lhm}, detect_keypoints, run_benchmark,
              aggregate, animate (AMASS motion), convert_lhm_params; server/ (env, setup, sync, tmux, SLURM)
notebooks/    demo_colab.ipynb (one image end to end on a 16 GB T4)
tests/        synthetic articulated tube + randomised SMPL-X-shaped model (CPU)
```

## What still needs you

- **Licences and downloads:** SMPL-X (smpl-x.is.tue.mpg.de), ICON/ECON data (`fetch_data.sh`), and 4D-Dress (4d-dress.ait.ethz.ch). These need registration in your name.
- **Run `D.inspect_take()` once on a real 4D-Dress take:** the loader reads pickle keys defensively, but confirm the names match.
- **LHM CLI:** check `inference_mesh.sh` arguments against the LHM README (marked lines in `scripts/run_baseline_lhm.sh`).
- **Pick the loss weights in `configs/C2_refined_fit.yaml`:** tune on 3–5 samples first (`--limit 5`), then freeze them for the full run.
