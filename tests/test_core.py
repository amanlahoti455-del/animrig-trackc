"""Unit tests on a synthetic articulated tube (no SMPL-X files, no GPU needed).

Run:  pytest -q tests
"""
import numpy as np
import pytest
import torch

from animrig.body.model import ToyBody
from animrig.eval.align import apply_similarity, procrustes
from animrig.eval.metrics import penetration_rate, surface_errors
from animrig.geometry.penetration import resolve_penetration
from animrig.skinning.skinning import blend_dqs, blend_lbs, repose
from animrig.skinning.transfer import transfer_knn, transfer_robust


def pose(elbow_deg=0.0, axis=(0, 0, 1)):
    a = np.deg2rad(elbow_deg) * np.asarray(axis, float)
    return {"global_orient": np.zeros(3), "body_pose": a, "transl": np.zeros(3)}


@pytest.fixture(scope="module")
def body():
    return ToyBody()


def cloth_from_body(body, offset=0.05, flare=0.0):
    """A 'garment': the body tube inflated by `offset`, flaring out near the far end."""
    V = body.v_template.numpy().astype(np.float64).copy()
    r = np.linalg.norm(V[:, 1:], axis=1, keepdims=True) + 1e-9
    x = V[:, :1]
    extra = offset + flare * np.clip((x - 1.5) / 0.5, 0, 1)
    V[:, 1:] = V[:, 1:] * (r + extra) / r
    return V, body.faces


def test_repose_identity(body):
    b = body(pose(0))
    V = b.vertices[0]
    W = torch.tensor(body.lbs_weights)
    out = repose(V, W, b.A[0], b.A[0], b.transl[0], b.scale[0], b.transl[0], b.scale[0])
    assert torch.allclose(out, V, atol=1e-5)


def test_repose_body_matches_forward(body):
    bs, bt = body(pose(0)), body(pose(70))
    W = torch.tensor(body.lbs_weights)
    out = repose(bs.vertices[0], W, bs.A[0], bt.A[0], bs.transl[0], bs.scale[0], bt.transl[0], bt.scale[0])
    assert torch.allclose(out, bt.vertices[0], atol=1e-4)


def test_repose_from_bent_source(body):
    bs, bt = body(pose(45)), body(pose(-30))
    W = torch.tensor(body.lbs_weights)
    out = repose(bs.vertices[0], W, bs.A[0], bt.A[0], bs.transl[0], bs.scale[0], bt.transl[0], bt.scale[0])
    assert torch.allclose(out, bt.vertices[0], atol=1e-3)


def test_dqs_equals_lbs_for_rigid(body):
    b = body(pose(60))
    W = torch.zeros(10, 2)
    W[:, 1] = 1
    assert torch.allclose(blend_dqs(b.A[0], W), blend_lbs(b.A[0], W), atol=1e-5)


def test_dqs_preserves_volume_under_twist(body):
    """Twist about the bone axis: LBS collapses the blend region, DQS should not."""
    from animrig.geometry.mesh_ops import signed_volume

    bs, bt = body(pose(0)), body(pose(150, axis=(1, 0, 0)))
    W = torch.tensor(body.lbs_weights)
    v0 = abs(signed_volume(bs.vertices[0].numpy(), body.faces))
    vols = {}
    for m in ["lbs", "dqs"]:
        out = repose(bs.vertices[0], W, bs.A[0], bt.A[0], bs.transl[0], bs.scale[0], bt.transl[0], bt.scale[0], method=m)
        vols[m] = abs(signed_volume(out.numpy(), body.faces)) / v0
    assert vols["dqs"] > vols["lbs"]
    assert abs(vols["dqs"] - 1) < 0.05


def test_transfer_knn_and_robust_normalised(body):
    b = body(pose(0))
    bV = b.vertices[0].numpy().astype(np.float64)
    V, F = cloth_from_body(body, 0.04, flare=0.4)
    for tr in [transfer_knn(V, bV, body.lbs_weights.astype(np.float64)),
               transfer_robust(V, F, bV, body.faces, body.lbs_weights.astype(np.float64), dist_thresh=0.06,
                               dist_relative=False)]:
        assert np.allclose(tr.weights.sum(1), 1, atol=1e-6)
        assert np.all(tr.weights >= 0)
        assert np.isfinite(tr.weights).all()


def test_robust_inpaints_far_region(body):
    b = body(pose(0))
    bV = b.vertices[0].numpy().astype(np.float64)
    V, F = cloth_from_body(body, 0.03, flare=0.5)
    tr = transfer_robust(V, F, bV, body.faces, body.lbs_weights.astype(np.float64), dist_thresh=0.06,
                         dist_relative=False)
    assert 0 < tr.info["frac_reliable"] < 1  # flare is unreliable -> inpainted
    far = ~tr.reliable
    # flare sits on the second bone -> inpainted weight for joint 1 should be high
    assert tr.weights[far, 1].mean() > 0.8


def test_penetration_fix(body):
    b = body(pose(0))
    bV = b.vertices[0].numpy().astype(np.float64)
    V, F = cloth_from_body(body, -0.03)  # garment inside the body everywhere
    assert penetration_rate(V, bV, body.faces)["pen_rate"] > 0.9
    Vf, st = resolve_penetration(V, F, bV, body.faces, eps=0.002, rounds=3)
    assert st["pen_rate_after"] < 0.01
    assert penetration_rate(Vf, bV, body.faces)["pen_rate"] < 0.01


def test_procrustes_and_metrics(body):
    V = body.v_template.numpy().astype(np.float64)
    rng = np.random.default_rng(0)
    A = np.linalg.qr(rng.normal(size=(3, 3)))[0]
    if np.linalg.det(A) < 0:
        A[:, 0] *= -1
    Y = apply_similarity(V, 1.7, A, np.array([0.3, -1, 2]))
    s, R, t = procrustes(V, Y)
    assert abs(s - 1.7) < 1e-6 and np.allclose(R, A, atol=1e-6)
    e = surface_errors(V, body.faces, V, body.faces, 5000)
    assert e["chamfer_cm"] < 0.05 and e["normal_err"] < 1e-3
