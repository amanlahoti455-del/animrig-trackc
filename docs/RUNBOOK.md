# Runbook: from zero to tables on the SSH GPU server

Run these commands in order. Everything after step 3 is resumable: if a job dies, run the same command again.

## 0. Laptop: SSH
```bash
ssh-keygen -t ed25519            # once
ssh-copy-id <user>@<server>      # or paste ~/.ssh/id_ed25519.pub into the server's ~/.ssh/authorized_keys
cat scripts/server/ssh_config.example >> ~/.ssh/config   # then edit HostName / User
ssh gpu
```
On Windows, use PowerShell's OpenSSH, or VS Code with the Remote-SSH extension, host `gpu`.

## 1. Server: code and environments
```bash
git clone <your-github-repo> ~/track_c && cd ~/track_c
nano scripts/server/env.sh          # set DATA_ROOT / WORK to a big disk (df -h)
bash scripts/server/setup_env.sh    # Miniforge + env "trackc" (set CUDA_TAG=cu118 for old drivers)
bash scripts/server/setup_env.sh econ   # then follow ECON's docs/installation-ubuntu.md
bash scripts/server/setup_env.sh lhm    # optional second baseline
source scripts/server/env.sh && conda activate trackc && pytest -q tests
```

## 2. Data (needs your registrations)
- **SMPL-X:** download `models_smplx_v1_1.zip` and unzip it so that `$DATA_ROOT/body_models/smplx/SMPLX_NEUTRAL.npz` exists.
- **4D-Dress:** download straight on the server if the links allow it (`wget`). Otherwise use `bash scripts/server/sync_data.sh push-data /local/4D-DRESS`.
- **Check the format once:**
  ```bash
  python -c "from animrig.data import fourddress as D; t=D.list_takes('$DATA_ROOT/4D-DRESS')[0]; D.inspect_take(t)"
  ```
  If the key names differ, add them to the alias tables at the top of `animrig/data/fourddress.py`.

## 3. Split, inputs, baselines, keypoints
```bash
python scripts/make_split_4ddress.py --root $DATA_ROOT/4D-DRESS --n_takes 40
python scripts/prepare_inputs.py --root $DATA_ROOT/4D-DRESS --split splits/4ddress_trackC.txt --out $WORK/inputs --white_bg
bash scripts/server/run_in_tmux.sh econ bash scripts/run_baseline_econ.sh     # env 'econ' inside
python scripts/detect_keypoints.py --inputs $WORK/inputs --out $WORK/keypoints
```

## 4. Tune on 5 samples, then run everything
```bash
python scripts/run_benchmark.py --config configs/C2_refined_fit.yaml --limit 5 refine.w_inside=50
python scripts/aggregate.py $WORK/outputs/C2_refined_fit --out /tmp/t && cat /tmp/t/trackC_targets.md
# once the weights are frozen:
bash scripts/server/run_in_tmux.sh all bash scripts/server/run_all_ablations.sh
tail -f logs/all_*.log          # Ctrl-c stops watching, not the job
tmux attach -t all              # Ctrl-b d to detach again
```
- **Two GPUs:** run `--shard 0/2` and `--shard 1/2` in two tmux sessions with `CUDA_VISIBLE_DEVICES=0` and `=1`.
- **SLURM:** `sbatch --array=0-3 --export=ALL,CONFIG=C4_full,NSHARD=4 scripts/server/benchmark.sbatch`

## 5. Results back to the laptop
```bash
bash scripts/server/sync_data.sh pull-results      # tables + every metrics.json
bash scripts/server/sync_data.sh pull-meshes C4_full   # meshes for figures
```

## 6. Qualitative animation
```bash
python scripts/animate.py --config configs/C4_full.yaml --econ_out $WORK/baselines/econ --name <id> \
   --motion <AMASS SMPL-X .npz> --every 4 --out $WORK/anim/<id>
```

## Checkpointing and crash behaviour
- **Per sample:** `metrics.json` is written atomically and last, and finished samples are skipped. A crash loses at most one sample (about a minute).
- **Failures:** a failed sample writes `error.txt` with the traceback and the run continues. Re-running retries it.
- **No long trainings:** the only optimisation (fit refinement) takes seconds per image, so no mid-run checkpoint is needed.
