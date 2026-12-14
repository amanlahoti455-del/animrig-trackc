# Evaluation protocol

## Split
Our benchmark evaluates on **CAPE** via `scripts/make_split_cape.py` (`splits/cape_trackC.txt`: 27 sequences across 7 subjects, 4M/3F, all 4 outfit types; 4D-Dress support via `make_split_4ddress.py` is also implemented).

- **Source frame:** the frame with the smallest body-pose norm (closest to standing).
- **Target frames:** 3 frames with **small, medium and large** pose difference, measured as the mean geodesic angle over the 21 body joints, at the 15th, 55th and 95th percentiles.
- **View:** frontal (`768x768` orthographic Z-buffer render on CAPE; camera `0004` on 4D-Dress).

The split file is committed, so the numbers are reproducible.

## Stage 1 (source frame, baseline reconstruction)
After alignment (below), we report:
- **Chamfer** (cm): the mean of the point-to-surface distances in both directions.
- **P2S** (cm): prediction to scan.
- **Normal error:** $1-|\cos|$ between the prediction's normal and the scan's normal at the closest point.

These use 20k area-uniform samples, with and without ICP refinement. The `C1_knn_baseline` run produces this table (`stage1_source.md`), together with the baseline's own compute log (`$WORK/baselines/econ/compute.json`).

## Track C (target frames)
For each target frame we report:
- Chamfer, P2S and normal error of the re-posed mesh against the target scan.
- **Joint-region** Chamfer and P2S: GT points within 10 cm of the GT hips, knees, shoulders and elbows, where skinning errors show up.
- **Penetration rate:** the share of re-posed vertices with $\phi_b<0$ against our posed body. The PDF's target is below 1%. We also report the mean and max depth.
- **Stretched triangles:** the share of faces whose longest edge grew by more than 2×, which catches tearing.
- **Volume change:** $|V_t-V_s|/V_s$, which catches LBS collapse.
- **Body-only reference:** the re-posed SMPL-X body alone. This is the floor for any method without cloth dynamics; state it in the report.

## Alignment
1. **Similarity Procrustes** on the 22 SMPL-X body joints: predicted body joints are aligned to the GT SMPL-X joints of the *same* frame, and the transform is applied to the clothed mesh. This removes the scale and depth ambiguity of a single image without looking at the clothing being evaluated.
2. **Optional rigid ICP** (20 iterations, 90% trimmed) to the scan, in the ICON/ECON style. Reported as `icp_*`.

On CAPE, GT joints are lifted from the zero-beta SMPL fits to SMPL-X via `CapeDataset`; on 4D-Dress, GT joints come from 4D-Dress's SMPL-X fits, run through the gendered SMPL-X model when `basic_info.pkl` gives a gender. Predictions use the neutral model, as ECON does.

## Without ground truth (in-the-wild photos)
`animrig.eval.metrics` also provides `silhouette_iou` and `keypoint_reprojection_error` for videos with held-out frames, and `scripts/animate.py` drives a reconstruction with AMASS motions for qualitative figures.

## Compute (Stage 1 rubric item)
Every sample's `metrics.json` holds the wall time, peak VRAM and GPU name. `aggregate.py` reports the max VRAM, seconds per sample and total GPU-hours per config. `vram_cap_gb: 16` limits the process to 16 GB even on a bigger card.
