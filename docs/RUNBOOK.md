# Runbook: reproducing Track C (Kaggle notebooks or SSH GPU server)

All benchmarks fit within a **16 GB GPU** (`Kaggle T4` or single server card). Everything after data prep is resumable by sample (`metrics.json` is written atomically last).

---

## Option A: Reproducing our reported CAPE & Wild runs (Kaggle T4, `notebooks/01`–`06`)

Use the modular Kaggle notebooks under [`notebooks/`](../notebooks/):
1. `01_prep_and_econ.ipynb` — builds `splits/cape_trackC.txt`, renders frontal `768x768` inputs + masks, extracts ViTPose keypoints, and runs Stage-1 ECON (`PIXIE`).
2. `02_ablations_part1.ipynb` & `03_ablations_part2.ipynb` — run `C1_knn_baseline`, `A_robust_no_refine`, `C2_refined_fit`, `C3_robust_transfer`, `C4_full`, and `C5_dqs` over CAPE.
3. `04_aggregate_and_visuals.ipynb` — aggregates tables and renders aligned qualitative comparisons.
4. `05a_wild_and_c4abs.ipynb` — Stage-1 ECON on the 4 Pexels wild photos + full 27-seq CAPE `C4_absolute`.
5. `05b_c2_tuning.ipynb` — 5-sequence refinement sweep + full 27-seq `C2_tuned` and `C4_tuned` (`configs/C2_tuned.yaml`, `configs/C4_tuned.yaml`).
6. `05c_wild_reeval.ipynb` — 4-photo × 3-pose wild benchmark across 7 configs (`scripts/eval_wild.py`).
7. `06_task3_smplestx.ipynb` — Stage-1 `SMPLest-X-H` + full 27-seq `A_smplestx_full` (`configs/A_smplestx_full.yaml`).

---

## Option B: CLI / SSH GPU Server Workflow (CAPE or 4D-Dress)

### 0. Laptop SSH setup (optional for cluster use)
```bash
ssh-keygen -t ed25519
ssh-copy-id <user>@<server>
cat scripts/server/ssh_config.example >> ~/.ssh/config   # edit HostName / User
ssh gpu
```

### 1. Code, environment, and CPU unit tests
```bash
git clone https://github.com/amanlahoti455-del/animrig-trackc.git ~/track_c && cd ~/track_c
nano scripts/server/env.sh          # set DATA_ROOT / WORK paths
bash scripts/server/setup_env.sh    # Miniforge + env "trackc"
bash scripts/server/setup_env.sh econ   # ECON baseline
source scripts/server/env.sh && conda activate trackc && pytest -q tests
```

### 2. Data (requires MPI / dataset registration)
- **SMPL-X:** download `models_smplx_v1_1.zip` so `$DATA_ROOT/body_models/smplx/SMPLX_NEUTRAL.npz` exists.
- **CAPE** (`splits/cape_trackC.txt`) or **4D-Dress** (if institutional licence is available). For 4D-Dress, inspect key names once:
  ```bash
  python -c "from animrig.data import fourddress as D; t=D.list_takes('$DATA_ROOT/4D-DRESS')[0]; D.inspect_take(t)"
  ```

### 3. Split, inputs, baselines, keypoints
```bash
# CAPE (matches our benchmark split):
python scripts/make_split_cape.py --root $DATA_ROOT/cape_release --n_takes 27 --out splits/cape_trackC.txt
python scripts/prepare_inputs_cape.py --root $DATA_ROOT/cape_release --split splits/cape_trackC.txt --out $WORK/inputs

# Or 4D-Dress:
# python scripts/make_split_4ddress.py --root $DATA_ROOT/4D-DRESS --n_takes 40
# python scripts/prepare_inputs.py --root $DATA_ROOT/4D-DRESS --split splits/4ddress_trackC.txt --out $WORK/inputs --white_bg

bash scripts/server/run_in_tmux.sh econ bash scripts/run_baseline_econ.sh
python scripts/detect_keypoints.py --inputs $WORK/inputs --out $WORK/keypoints
```

### 4. Run configs & aggregate
```bash
python scripts/run_benchmark.py --config configs/C4_tuned.yaml --limit 5
python scripts/aggregate.py $WORK/outputs/* --out results/

# In-the-wild evaluation (4 photos x 3 relative poses):
python scripts/eval_wild.py --inputs wild/inputs --keypoints wild/keypoints \
  --econ_out wild/econ --smplx_dir $DATA_ROOT/body_models --out wild/results
```
- **Multi-GPU / SLURM sharding:** run `--shard 0/2` and `--shard 1/2` with `CUDA_VISIBLE_DEVICES=0,1`, or submit `scripts/server/benchmark.sbatch`.

### 5. Rigged GLB export & motion rendering
```bash
# Export a portable glTF 2.0 rigged mesh (SMPL-X skeleton + top-4 LBS weights):
python scripts/export_glb.py --config configs/C4_absolute.yaml --econ_out wild/econ \
  --name wild_04_beige_hoodie --smplx_dir $DATA_ROOT/body_models --out results/rigged_assets/wild_04_rigged.glb

# Export OBJ sequence (AMASS motion) or side-by-side comparison GIFs (CAPE motion):
python scripts/animate.py --config configs/C4_full.yaml --econ_out $WORK/baselines/econ \
  --name <id> --motion <AMASS_SMPLX.npz> --every 4 --out $WORK/anim/<id>
```
