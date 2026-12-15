"""Loaders, split parsing, config inheritance and aggregation on fake files."""
import json
import os
import pickle
import subprocess
import sys

import numpy as np

from animrig.data import fourddress as D
from animrig.data.split import read_split, take_ref
from animrig.utils.config import load_config

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def make_fake_take(root):
    t = os.path.join(root, "00122", "Outer", "Take2")
    for sub in ["Meshes_pkl", "SMPLX", "Semantic/labels", "Capture/0004/images", "Capture/0004/masks"]:
        os.makedirs(os.path.join(t, sub), exist_ok=True)
    for f in [11, 21, 31]:
        V = np.random.rand(10, 3)
        pickle.dump({"vertices": V, "faces": np.array([[0, 1, 2]]), "colors": np.zeros((10, 3))},
                    open(os.path.join(t, "Meshes_pkl", f"mesh-f{f:05d}.pkl"), "wb"))
        pickle.dump({"global_orient": np.zeros(3), "body_pose": np.full(63, 0.01 * f), "betas": np.zeros(10),
                     "transl": np.zeros(3)}, open(os.path.join(t, "SMPLX", f"mesh-f{f:05d}_smplx.pkl"), "wb"))
        pickle.dump({"scan_labels": np.zeros(10, int)}, open(os.path.join(t, "Semantic/labels", f"label-f{f:05d}.pkl"), "wb"))
    return t


def test_fourddress_loader(tmp_path):
    make_fake_take(str(tmp_path))
    takes = D.list_takes(str(tmp_path))
    assert len(takes) == 1 and D.list_frames(takes[0]) == [11, 21, 31]
    fr = D.load_frame(takes[0], 21)
    assert fr.vertices.shape == (10, 3) and fr.labels.shape == (10,)
    assert fr.smplx["body_pose"].shape == (1, 63)
    D.inspect_take(takes[0])


def test_split_and_config(tmp_path):
    sp = tmp_path / "s.txt"
    sp.write_text("00122/Outer/Take2 11 0004 small:21 large:31\n")
    s = read_split(str(sp))[0]
    assert s.id == "00122_Outer_Take2_f00011_c0004" and s.targets == [("small", 21), ("large", 31)]
    assert os.path.normpath(take_ref("/r", s).path) == os.path.normpath("/r/00122/Outer/Take2")
    os.environ["DATA_ROOT"] = "/data"
    cfg = load_config(os.path.join(ROOT, "configs", "C4_full.yaml"), ["transfer.dist_thresh=0.07"])
    assert cfg["name"] == "C4_full" and cfg["transfer"]["method"] == "robust"
    assert cfg["refine"]["enabled"] and cfg["penetration"]["enabled"]
    assert cfg["transfer"]["dist_thresh"] == 0.07 and cfg["data_root"] == "/data/4D-DRESS"
    c4t = load_config(os.path.join(ROOT, "configs", "C4_tuned.yaml"))
    assert c4t["name"] == "C4_tuned" and c4t["refine"]["optimise_betas"] is False and c4t["refine"]["w_inside"] == 800.0
    c4ta = load_config(os.path.join(ROOT, "configs", "C4_tuned_abs.yaml"))
    assert c4ta["name"] == "C4_tuned_abs" and c4ta["refine"]["optimise_betas"] is False and c4ta["penetration"]["mode"] == "absolute"
    asx = load_config(os.path.join(ROOT, "configs", "A_smplestx_full.yaml"))
    assert asx["name"] == "A_smplestx_full" and asx["baseline"]["type"] == "generic"


def test_aggregate(tmp_path):
    run = tmp_path / "C1_knn_baseline"
    for i in range(3):
        d = run / f"s{i}"
        d.mkdir(parents=True)
        t = {"chamfer_cm": 2.0 + i, "p2s_cm": 1.0, "normal_err": 0.1, "joint_chamfer_cm": 3.0, "pen_rate": 0.0}
        json.dump({"source": {"chamfer_cm": 1.5, "p2s_cm": 1.0, "normal_err": 0.1},
                   "targets": {"small": t, "large": t}, "compute": {"peak_vram_gb": 1.2, "wall_s": 10.0}},
                  open(d / "metrics.json", "w"))
    out = tmp_path / "res"
    subprocess.check_call([sys.executable, os.path.join(ROOT, "scripts", "aggregate.py"), str(run), "--out", str(out)])
    md = (out / "trackC_targets.md").read_text()
    assert "C1_knn_baseline" in md and "| all |" in md.replace("| all | ", "| all |")
