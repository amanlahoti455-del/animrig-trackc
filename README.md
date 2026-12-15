# Animation-Ready 3D Clothed Humans from a Single Image (`animrig`)

**Problem Statement 1 — Track C (Animation-ready):** Given a single image of a clothed person and a Stage-1 reconstruction ([ECON](https://github.com/YuliangXiu/ECON) with PIXIE, or [SMPLest-X-H](https://github.com/waanqii/SMPLest-X) paired with ECON cloth), produce an animation-ready rigged mesh paired with SMPL-X that re-poses cleanly with low skinning tearing and minimal self-penetration.

Everything in `animrig` runs end-to-end on a single 16 GB GPU (Kaggle T4) with no training required.

![End-to-end Track C pipeline](results/figures/fig_pipeline.png)

---

## Method Overview

1. **Frame Synchronisation (`animrig/fit/camera.py`, `animrig/body/model.py`):** Solves similarity Procrustes between native SMPL-X vertices and ECON's saved body so all downstream operations differentiate smoothly back into ECON's normalised camera frame.
2. **Two-Stage Fit Refinement (`C2`, `animrig/fit/refine.py`):** Optimises global pose, body pose, translation, and (optionally) shape $\beta$ against 2D ViTPose keypoints, differentiable silhouette IoU, joint-limit hinges, and cloth-containment SDF loss. **Shape-locked tuning (`C2_tuned`, `C4_tuned`)** fixes $\beta$ with `inside_margin=0.012`, `w_inside=800.0`, `w_sil=0.3` to prevent body bloat inside garments.
3. **Reliability-Filtered Bi-Laplacian Skinning Transfer (`C3`, `animrig/skinning/transfer.py`):** Retains weights from the $k=5$ nearest body vertices only when distance and normal alignment ($\ge \cos 30^\circ$) are reliable, then solves smooth bi-Laplacian inpainting $(Q_{UU} + 10^{-8} I) W_U = -Q_{UK} W_K$ over unreliable vertices (bridges limb gaps, coats, and sleeves).
4. **Collision Control (`C4`, `animrig/geometry/penetration.py` & `mesh_ops.py`):** Joint-region Laplacian smoothing paired with outward body-normal SDF projection in two modes:
   - **`relative` (`C4_full`, `C4_tuned`):** Preserves initial inside clearance ($\tau_i = \min(\epsilon, \phi^{\text{src}}_i)$).
   - **`absolute` (`C4_absolute`):** Projects all cloth outward to $\tau_i = \epsilon = 2\text{ mm}$ to eliminate cloth–body intersection.
5. **Dual-Quaternion Skinning (`C5`, `animrig/skinning/skinning.py`):** Hemisphere-aligned DQS option (`dqs: true`).
6. **Second Stage-1 Body Predictor (`A_smplestx_full`):** Swaps PIXIE for `SMPLest-X-H` (~0.41 s/img, 2.92 GB VRAM), aligns joints into ECON's frame (`scripts/convert_lhm_params.py`), and runs the `C4_full` rigging pipeline.

---

## Key Results

### 1. CAPE Benchmark (`splits/cape_trackC.txt`, 27 sequences × 3 pose magnitudes = 81 targets/config)

From [`results/trackC_targets.md`](results/trackC_targets.md):

| Config | Chamfer (cm) ↓ | P2S (cm) ↓ | Normal err ↓ | Joint Ch. (cm) ↓ | ICP Ch. (cm) ↓ | Pen. (%) ↓ | Max Pen. (cm) ↓ | Stretch (%) ↓ | Edge p99 ↓ | Vol. Δ (%) ↓ | Body Ch. (cm) ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `C1_knn_baseline` | 4.474 | 4.764 | 0.286 | 3.800 | 1.870 | 4.74% | 2.203 | 0.55% | 1.623 | 1.73% | **4.396** |
| `A_robust_no_refine` | 4.481 | 4.770 | **0.284** | 3.802 | **1.868** | 4.72% | 2.198 | **0.42%** | **1.562** | 1.74% | **4.396** |
| `C2_refined_fit` | **4.467** | 4.681 | 0.291 | **3.758** | 1.928 | 8.24% | 2.512 | 0.64% | 1.677 | 1.74% | 4.574 |
| `C3_robust_transfer` | 4.477 | 4.694 | 0.289 | 3.763 | 1.933 | 8.22% | 2.464 | 0.55% | 1.668 | 1.74% | 4.574 |
| `C4_full` | 4.470 | **4.671** | 0.288 | 3.775 | 1.934 | 7.43% | 2.032 | 0.58% | 1.731 | 1.86% | 4.574 |
| `C5_dqs` | 4.521 | 4.776 | 0.288 | 3.876 | 1.992 | 6.80% | 2.023 | 0.59% | 1.733 | 2.25% | 4.574 |
| `C4_absolute` | 4.477 | 4.705 | 0.288 | 3.774 | 1.930 | **0.01%** | **0.065** | 0.65% | 1.796 | 1.87% | 4.574 |
| `C2_tuned` ($\beta$ fixed) | 4.480 | 4.799 | 0.288 | 3.813 | 1.878 | 6.68% | 2.078 | 0.58% | 1.644 | **1.70%** | **4.396** |
| `C4_tuned` ($\beta$ fixed) | 4.483 | 4.783 | **0.284** | 3.833 | 1.881 | 5.55% | 1.595 | 0.50% | 1.663 | 1.87% | **4.396** |
| `A_smplestx_full` | 5.198 | 5.518 | 0.305 | 4.436 | 2.376 | 15.54% | 3.844 | 0.50% | 1.701 | 2.03% | 4.575 |

**Main takeaways:**
- **Robust transfer (`A_robust_no_refine`, `C3_robust_transfer`)** cuts stretched triangles by **25%** vs `C1` (0.55% → 0.42%, 78/81 wins, Wilcoxon $p=1.5\times10^{-8}$) and p99 edge distortion (1.623 → 1.562, 77/81 wins).
- **Shape-locked tuning (`C2_tuned`, `C4_tuned`)** eliminates body-shape bloat present in unconstrained `C2` (`Body Ch.` 4.574 → 4.396 cm across 81/81 targets), restores ICP Chamfer (1.934 → 1.881 cm), and cuts `C4_full` penetration depth by **21.5%** (2.032 → 1.595 cm).
- **Absolute penetration projection (`C4_absolute`)** meets the `<1%` target cleanly on CAPE (**0.01%** penetration rate, **0.065 cm** max depth across all 81 targets) with unchanged bidirectional Chamfer (4.477 vs 4.470 cm, $p=0.18$).
- **`SMPLest-X-H` (`A_smplestx_full`)** runs Stage-1 body inference $359\times$ faster than ECON (0.41 s vs 145.7 s per sample, 2.92 GB vs 10.19 GB VRAM) and improves bare-body P2S (4.380 vs 4.404 cm, 22/27 sequences), showing why stronger Stage-1 bodies must also condition garment synthesis rather than swapping beneath PIXIE-sculpted ECON cloth post-hoc (where reliable surface matches drop 90.7% → 78.9%).

![CAPE quantitative ablations](results/figures/fig_ablations.png)

### 2. In-the-Wild Loose Clothing (`scripts/eval_wild.py`, 4 Pexels photos × 3 relative poses = 12 targets/config)

From [`results/wild_summary.md`](results/wild_summary.md) and [`results/yolo_kp_summary.md`](results/yolo_kp_summary.md) (independent `yolo11x-pose` check, [`wild_renders/yolo_kp_check.png`](results/wild_renders/yolo_kp_check.png)):

| Config (`n=12`) | Body Sil IoU ↑ | ViTPose (px) ↓ | YOLO11x (px) ↓ | Pen. (%) ↓ | Max Pen. (cm) ↓ | Stretch (%) ↓ | Edge p99 ↓ | Vol. Δ (%) ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `C1_knn_baseline` | **0.799** | 27.79 | 27.04 | 12.46% | 5.97 | 3.21% | 6.92 | 5.73% |
| `A_robust_no_refine` | **0.799** | 27.79 | 27.04 | 12.15% | 4.73 | **2.36%** | 3.65 | **3.83%** |
| `C2_refined_fit` | 0.757 | **16.60** | **16.81** | 19.85% | 6.29 | 3.56% | 7.54 | 7.21% |
| `C3_robust_transfer` | 0.757 | **16.60** | **16.81** | 19.61% | 6.42 | 3.13% | 4.86 | 5.46% |
| `C4_full` | 0.757 | **16.60** | **16.81** | 18.53% | 4.37 | 3.16% | 4.33 | 5.58% |
| `C4_absolute` | 0.757 | **16.60** | **16.81** | **0.02%** | **0.14** | 3.64% | 4.48 | 10.57% |
| `C5_dqs` | 0.757 | **16.60** | **16.81** | 18.14% | 4.38 | 2.43% | **2.99** | 6.07% |

Only **`C4_absolute` (0.02% penetration, 0.14 cm max depth)** satisfies the brief's `<1%` collision target on unseen loose-clothing photographs, while fit refinement cuts 2D error by **40.3%** on ViTPose and **37.8%** on held-out `yolo11x-pose` (`6.80 px` detector agreement) and robust weight transfer halves tail edge tearing.

![In-the-wild loose-garment evaluation](results/figures/fig_wild.png)

### 3. Continuous Motion Demo & Portable Rigged `.glb` Assets

Continuous motion render (`scripts/render_motion_gif.py`, `480px` per panel) and standard glTF 2.0 rigged exports (`scripts/export_glb.py`, packing the 55-joint SMPL-X hierarchy, inverse bind matrices, top-4 normalised LBS skinning weights, and embedded keyframe animations — noting standard glTF LBS drops SMPL-X pose correctives):

![Wild trench-coat continuous motion C1 vs C4_absolute](results/demos/wild_02_C1_vs_C4abs.gif)

| Sample & Trajectory | Rigged `.glb` Asset | Highlights |
|---|---|---|
| `wild_02_trench_flare` cyclic walk/squat/reach (`20` frames) | [`wild_02_C4_absolute_rigged.glb`](results/rigged_assets/wild_02_C4_absolute_rigged.glb) (`99.76%` top-4 weights) | Eliminates `C1` hip/coat spikes and drops collisions from `14.38%–14.60%` to **`0.00%`** (`0.74%–2.63%` stretch) |
| `wild_04_beige_hoodie` cyclic walk/squat/reach (`20` frames) | [`wild_04_C4_absolute_rigged.glb`](results/rigged_assets/wild_04_C4_absolute_rigged.glb) (`99.56%` top-4 weights) | Exports full pocket-hoodie rigged character with `55` SMPL-X joints |
| `03383_shortlong_ATUsquat` real CAPE mocap (`12` frames) | [`cape_03383_squat_C4_absolute_rigged.glb`](results/rigged_assets/cape_03383_squat_C4_absolute_rigged.glb) (`99.77%` top-4 weights) | Real CAPE deep-squat mocap (`0.00%–0.01%` pen vs `4.04%–4.28%` on `C1`) |

---

## Notebooks & Reproducing Runs (Kaggle 16 GB T4)

All experiments are scripted via standalone notebooks in [`notebooks/`](notebooks/):

| Notebook | Purpose | Outputs |
|---|---|---|
| `01_prep_and_econ.ipynb` | CAPE split, renders, ViTPose keypoints, Stage-1 ECON (PIXIE) | `nb1-econ-outputs` |
| `02_ablations_part1.ipynb` | Run `C1_knn_baseline`, `A_robust_no_refine`, `C2_refined_fit` | `outputs/` |
| `03_ablations_part2.ipynb` | Run `C3_robust_transfer`, `C4_full`, `C5_dqs` | `outputs/` |
| `04_aggregate_and_visuals.ipynb` | Aggregate CAPE metrics and render Procrustes+ICP comparison grids | `results/`, qualitative PNGs |
| `05a_wild_and_c4abs.ipynb` | Stage-1 ECON on 4 wild photos + full 27-seq CAPE `C4_absolute` | `wild_outputs.zip`, `c4abs_outputs.zip` |
| `05b_c2_tuning.ipynb` | 5-seq refinement sweep + full 27-seq `C2_tuned` & `C4_tuned` | `tune5_outputs.zip`, `c2tuned_outputs.zip` |
| `05c_wild_reeval.ipynb` | 4-photo × 3 relative-pose wild benchmark across 7 configs | `wild_reeval_outputs.zip` |
| `05d_wave2_wild.ipynb` | Independent `yolo11x-pose` keypoint evaluation across wild configs | `wave2_outputs.zip` |
| `06_task3_smplestx.ipynb` | Stage-1 `SMPLest-X-H` + full 27-seq `A_smplestx_full` (`configs/A_smplestx_full.yaml`) | `task3_A_smplestx_full_outputs.zip` |

*(Kaggle code dataset note: notebooks `01`–`04` expect Kaggle dataset slug `track-c-code`, while `05a`–`06` expect `track1-c-code`; both point to this `track_c/` tree.)*

### Quick Local Verification & Commands

```bash
pip install -r requirements.txt
pytest tests/ -q

# Run a single CAPE configuration locally
python scripts/run_benchmark.py --config configs/C4_tuned.yaml \
  dataset=cape data_root=/path/to/CAPE smplx_dir=/path/to/smplx \
  split=splits/cape_trackC.txt inputs_dir=/path/to/inputs \
  keypoints_dir=/path/to/keypoints baseline.out_dir=/path/to/econ \
  output_root=outputs name=C4_tuned

# Aggregate multiple configs into CSV/Markdown tables
python scripts/aggregate.py outputs/* --out results/

# Run in-the-wild relative-pose evaluation
python scripts/eval_wild.py --inputs wild/inputs --keypoints wild/keypoints \
  --econ_out wild/econ --smplx_dir /path/to/smplx --out wild/results

# Export a Blender/Unity-ready glTF 2.0 rigged mesh (.glb)
python scripts/export_glb.py --config configs/C4_absolute.yaml \
  --econ_out wild/econ --name wild_04_beige_hoodie \
  --smplx_dir /path/to/smplx --out results/rigged_assets/wild_04_rigged.glb
```

---

## Repository Layout

- `animrig/` — core package (`body/`, `data/`, `fit/`, `skinning/`, `geometry/`, `eval/`, `utils/` incl. `glb.py`, `pipeline.py`)
- `configs/` — YAML configs (`default.yaml`, `C1_knn_baseline.yaml`, `A_robust_no_refine.yaml`, `C2_refined_fit.yaml`, `C2_tuned.yaml`, `C3_robust_transfer.yaml`, `C4_full.yaml`, `C4_tuned.yaml`, `C4_absolute.yaml`, `C5_dqs.yaml`, `A_smplestx_full.yaml`, `A_lhm_full.yaml`)
- `scripts/` — CLI entry points (`run_benchmark.py`, `eval_wild.py`, `export_glb.py`, `render_motion_gif.py`, `aggregate.py`, `animate.py`, `convert_lhm_params.py`, `make_split_cape.py`, `prepare_inputs_cape.py`, `detect_keypoints.py`, plus 4D-Dress helpers)
- `splits/` — committed CAPE 27-sequence split (`cape_trackC.txt`)
- `results/` — aggregated CSV & Markdown tables (`stage1_source.*`, `trackC_targets.*`, `wild_summary.*`, `wild_per_pose.*`), `paired_tests.json`, report PNGs (`results/figures/`), CAPE qualitative renders (`results/qualitative_cape/`), wild garment grids (`results/wild_renders/`), continuous motion GIFs (`results/demos/`), and animated rigged `.glb` exports (`results/rigged_assets/`)
- `notebooks/` — reproducible Kaggle notebooks `01` through `06` + `demo_colab.ipynb`
- `report/` — 5-page final report ([`3dcv_report.pdf`](report/3dcv_report.pdf)), LaTeX source ([`main.tex`](report/main.tex)), and vector figures (`report/figures/`)
- `docs/` — [`ARCHITECTURE.md`](docs/ARCHITECTURE.md), [`EVALUATION.md`](docs/EVALUATION.md), [`RUNBOOK.md`](docs/RUNBOOK.md)
- `tests/` — unit tests (`test_core.py`, `test_io.py`, `test_pipeline.py`, `test_cape.py`, `test_smplx_wrapper.py`, `test_glb.py`)
