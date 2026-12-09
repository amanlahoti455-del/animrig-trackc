"""SMPLXBody must match smplx.SMPLX exactly, and re-posing the body must reproduce the forward pass.
Uses a randomly generated model file with the real SMPL-X array shapes (no licence needed)."""
import numpy as np
import pytest
import torch

smplx = pytest.importorskip("smplx")


@pytest.fixture(scope="module")
def model_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("bm")
    (d / "smplx").mkdir()
    rng = np.random.default_rng(0)
    V, J = 10475, 55
    Jreg = rng.random((J, V)); Jreg /= Jreg.sum(1, keepdims=True)
    W = rng.random((V, J)) ** 4; W /= W.sum(1, keepdims=True)
    parents = np.array([-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19, 15, 15, 15] + [20] * 15 + [21] * 15)
    kt = np.stack([np.where(parents < 0, 4294967295, parents), np.arange(J)]).astype(np.int64)
    np.savez(d / "smplx" / "SMPLX_NEUTRAL.npz", v_template=rng.normal(size=(V, 3)) * 0.3,
             f=rng.integers(0, V, size=(20908, 3)), J_regressor=Jreg, weights=W,
             posedirs=rng.normal(size=(V, 3, 486)) * 1e-3, shapedirs=rng.normal(size=(V, 3, 400)) * 1e-2,
             kintree_table=kt, hands_componentsl=np.eye(45), hands_meanl=np.zeros(45),
             hands_componentsr=np.eye(45), hands_meanr=np.zeros(45), lmk_faces_idx=np.zeros(51, int),
             lmk_bary_coords=np.ones((51, 3)) / 3, dynamic_lmk_faces_idx=np.zeros((79, 17), int),
             dynamic_lmk_bary_coords=np.ones((79, 17, 3)) / 3)
    return str(d)


def test_matches_smplx_and_reposes(model_dir):
    from animrig.body.model import SMPLXBody
    from animrig.skinning.skinning import repose

    b = SMPLXBody(model_dir)
    rng = np.random.default_rng(1)
    p = {"global_orient": rng.normal(size=3) * 0.3, "body_pose": rng.normal(size=63) * 0.2,
         "betas": rng.normal(size=10), "transl": np.array([0.1, 0.2, 0.3])}
    o = b(p)
    ref = b.layer(**{k: torch.as_tensor(v, dtype=torch.float32)[None] for k, v in p.items()})
    assert (o.vertices - ref.vertices).abs().max() < 1e-5
    p2 = dict(p, body_pose=rng.normal(size=63) * 0.3)
    o2 = b(p2)
    out = repose(o.vertices[0], torch.tensor(b.lbs_weights), o.A[0], o2.A[0], o.transl[0], o.scale[0],
                 o2.transl[0], o2.scale[0], o.pose_offsets[0], o2.pose_offsets[0])
    assert (out - o2.vertices[0]).abs().max() < 1e-4
