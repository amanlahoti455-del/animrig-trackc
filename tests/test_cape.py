"""Tests for the CAPE loader, frontal renderer, and split support."""
import os
import pickle

import numpy as np

from animrig.data import cape as C
from animrig.data.split import read_split, take_ref


def _make_fake_cape(root):
    os.makedirs(os.path.join(root, "misc"), exist_ok=True)
    tris = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.uint32)
    np.save(os.path.join(root, "misc", "smpl_tris.npy"), tris)
    with open(os.path.join(root, "misc", "subj_genders.pkl"), "wb") as f:
        pickle.dump({"03383": "female"}, f)
    seq_dir = os.path.join(root, "sequences", "03383", "shortlong_demo")
    os.makedirs(seq_dir, exist_ok=True)
    verts = np.array([
        [-0.2, -0.5, 0.1],
        [0.2, -0.5, 0.1],
        [0.2, 0.5, 0.1],
        [-0.2, 0.5, 0.1],
    ], dtype=np.float64)
    for idx in [1, 11, 21]:
        pose = np.zeros(72, dtype=np.float64)
        pose[3:6] = 0.05 * idx
        np.savez(
            os.path.join(seq_dir, f"shortlong_demo.{idx:06d}.npz"),
            transl=np.zeros(3, dtype=np.float64),
            v_cano=verts,
            pose=pose,
            v_posed=verts,
        )
    return root


def test_cape_loader_and_render(tmp_path):
    root = _make_fake_cape(str(tmp_path))
    takes = C.list_takes(root)
    assert len(takes) == 1
    t = takes[0]
    assert C.list_frames(t) == [1, 11, 21]
    assert C.subject_gender(root, t.subject) == "female"
    fr = C.load_frame(t, 11)
    assert fr.vertices.shape == (4, 3) and fr.faces.shape == (2, 3)
    assert fr.smplx["body_pose"].shape == (1, 63)

    rgb, mask = C.render_frontal(fr.vertices, fr.faces, size=64)
    assert rgb.shape == (64, 64, 3) and rgb.dtype == np.uint8
    assert mask.shape == (64, 64) and (mask > 0).any()


def test_cape_split(tmp_path):
    sp = tmp_path / "cape.txt"
    sp.write_text("03383/shortlong_demo 1 front small:11 large:21\n")
    s = read_split(str(sp))[0]
    assert s.id == "03383_shortlong_demo_f00001_cfront"
    ref = take_ref("/cape", s, dataset="cape")
    assert ref.subject == "03383" and ref.sequence == "shortlong_demo"
