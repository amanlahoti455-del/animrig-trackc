"""End-to-end pipeline + fit refinement on the synthetic tube body."""
import numpy as np
import torch

from animrig.body.model import ToyBody
from animrig.data.baselines import Reconstruction
from animrig.eval.evaluate import evaluate_mesh
from animrig.fit.camera import OrthographicCamera
from animrig.fit.refine import RefineConfig, refine_fit
from animrig.pipeline import TargetSpec, run_pipeline
from animrig.skinning.skinning import repose
from tests.test_core import cloth_from_body, pose


def test_pipeline_end_to_end():
    body = ToyBody()
    V, F = cloth_from_body(body, 0.04, flare=0.2)
    # ground truth: the garment re-posed with the body's own weights (dense binding)
    bs, bt = body(pose(0)), body(pose(80))
    Wgt = torch.tensor(body.lbs_weights)
    Vgt = repose(torch.tensor(V, dtype=torch.float32), Wgt, bs.A[0], bt.A[0], bs.transl[0], bs.scale[0],
                 bt.transl[0], bt.scale[0]).numpy().astype(np.float64)

    recon = Reconstruction("toy", V, F, None, pose(0), bs.vertices[0].numpy(), body.faces)
    results = {}
    for method in ["knn", "robust"]:
        cfg = {"transfer": {"method": method, "k": 5, "dist_thresh": 0.06, "dist_relative": False},
               "skinning": "lbs", "pose_correctives": False,
               "penetration": {"enabled": True, "eps": 0.002}}
        res = run_pipeline(cfg, body, recon, [TargetSpec("bend80", pose(80))])
        t = res.targets["bend80"]
        m = evaluate_mesh(t["V"], F, t["body_J"], Vgt, F, bt.joints[0].numpy().astype(np.float64),
                          {"n_samples": 5000, "icp": False, "align": "none"})
        results[method] = m
        assert m["chamfer_cm"] < 2.0, (method, m)
        assert t["stats"]["pen_rate_after"] < 0.01
    print(results)


def test_refine_recovers_translation():
    body = ToyBody()
    V, F = cloth_from_body(body, 0.03)
    cam = OrthographicCamera(s=100, tx=20, ty=128, flip_y=True, height=256, width=256)
    # synthetic mask from the true (unshifted) cloth projection
    uv = cam.project(torch.tensor(V, dtype=torch.float32)).numpy()
    mask = np.zeros((256, 256), np.uint8)
    for u, v in uv:
        mask[max(0, int(v) - 4):int(v) + 4, max(0, int(u) - 4):int(u) + 4] = 1
    init = pose(0)
    init["transl"] = np.array([0.15, 0.1, 0.0])
    cfg = RefineConfig(stage1_iters=150, stage2_iters=0, lr=0.01, w_kp=0, w_sil=1.0, w_inside=10.0,
                       w_angle=0, sil_res=64, log_every=0)
    out, hist = refine_fit(body, init, cam, V, F, mask=mask, cfg=cfg)
    assert np.linalg.norm(out["transl"][0][:2]) < 0.05, out["transl"]
    assert hist["loss"][-1] < hist["loss"][0]
