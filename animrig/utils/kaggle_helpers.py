"""Helpers for modular multi-notebook Kaggle workflows and checkpoint resuming."""
from __future__ import annotations

import glob
import os
import shutil
from typing import Dict, List


def setup_repo(repo_dir: str = "/kaggle/working/track_c") -> str:
    """Copy `track_c` from `/kaggle/input` into writable `/kaggle/working/track_c` if needed."""
    if not os.path.exists(os.path.join(repo_dir, "animrig", "pipeline.py")):
        hits = sorted(glob.glob("/kaggle/input/**/animrig/pipeline.py", recursive=True))
        if hits:
            src_repo = os.path.dirname(os.path.dirname(hits[0]))
            shutil.copytree(src_repo, repo_dir, dirs_exist_ok=True)
    if not os.path.exists(os.path.join(repo_dir, "animrig", "pipeline.py")):
        raise FileNotFoundError(
            "Could not find track_c under /kaggle/input. Attach your track-c-code dataset."
        )
    return repo_dir


def discover_inputs(work_dir: str = "/kaggle/working/trackc_work") -> Dict[str, str]:
    """Auto-discover SMPL-X, CAPE, and any prior notebook outputs attached under `/kaggle/input`."""
    smplx_hits = sorted(glob.glob("/kaggle/input/**/SMPLX_NEUTRAL.npz", recursive=True))
    if not smplx_hits:
        raise FileNotFoundError("SMPLX_NEUTRAL.npz not found under /kaggle/input. Attach smplx-models.")
    smplx_dir = os.path.dirname(os.path.dirname(smplx_hits[0]))

    cape_hits = sorted(glob.glob("/kaggle/input/**/smpl_tris.npy", recursive=True))
    if not cape_hits:
        raise FileNotFoundError("smpl_tris.npy not found under /kaggle/input. Attach cape-subset.")
    cape_root = os.path.dirname(os.path.dirname(cape_hits[0]))

    # Prior Notebook 1 outputs (inputs, keypoints, baselines/econ) if attached
    inputs_dir = os.path.join(work_dir, "inputs")
    for p in sorted(glob.glob("/kaggle/input/**/inputs/images", recursive=True)):
        inputs_dir = os.path.dirname(p)
        break

    keypoints_dir = os.path.join(work_dir, "keypoints")
    for p in sorted(glob.glob("/kaggle/input/**/keypoints/*.npy", recursive=True)):
        keypoints_dir = os.path.dirname(p)
        break

    econ_dir = os.path.join(work_dir, "baselines", "econ")
    for p in sorted(glob.glob("/kaggle/input/**/econ/obj/*_0_full.obj", recursive=True)):
        econ_dir = os.path.dirname(os.path.dirname(os.path.dirname(p)))
        break

    os.makedirs(work_dir, exist_ok=True)
    os.environ["DATA_ROOT"] = os.path.dirname(smplx_dir)
    os.environ["SMPLX_DIR"] = smplx_dir
    os.environ["CAPE_ROOT"] = cape_root
    os.environ["WORK"] = work_dir
    os.environ["HF_HOME"] = "/tmp/hf_cache"

    return {
        "smplx_dir": smplx_dir,
        "cape_root": cape_root,
        "work_dir": work_dir,
        "inputs_dir": inputs_dir,
        "keypoints_dir": keypoints_dir,
        "econ_dir": econ_dir,
    }


def restore_output_checkpoints(work_dir: str = "/kaggle/working/trackc_work") -> int:
    """Copy any completed `<config>/<sample>/metrics.json` (and meshes) from `/kaggle/input` into `work_dir/outputs`.

    Because `run_benchmark.py` skips samples that already have `metrics.json`, attaching an earlier
    notebook version automatically resumes from the last completed sample without re-running work.
    """
    dst_outputs = os.path.join(work_dir, "outputs")
    os.makedirs(dst_outputs, exist_ok=True)
    restored = 0
    for mpath in sorted(glob.glob("/kaggle/input/**/outputs/*/*/metrics.json", recursive=True)):
        sample_dir = os.path.dirname(mpath)
        sample_id = os.path.basename(sample_dir)
        cfg_name = os.path.basename(os.path.dirname(sample_dir))
        target_dir = os.path.join(dst_outputs, cfg_name, sample_id)
        if os.path.exists(os.path.join(target_dir, "metrics.json")):
            continue
        shutil.copytree(sample_dir, target_dir, dirs_exist_ok=True)
        restored += 1
    return restored


def find_all_output_runs(work_dir: str = "/kaggle/working/trackc_work") -> List[str]:
    """Collect unique `<config>` directories across `/kaggle/input/**/outputs/*` and `work_dir/outputs/*`."""
    by_name: Dict[str, str] = {}
    for root in glob.glob("/kaggle/input/**/outputs/*", recursive=True) + glob.glob(os.path.join(work_dir, "outputs", "*")):
        if os.path.isdir(root) and glob.glob(os.path.join(root, "*", "metrics.json")):
            by_name[os.path.basename(root)] = root
    return [by_name[k] for k in sorted(by_name)]
