"""2D keypoints: detector wrappers and the SMPL-X <-> COCO-17 correspondence.

Default detector: ViTPose through Hugging Face `transformers`
(`usyd-community/vitpose-base-simple`, COCO-17 output). Needs a person box,
which we take from the person mask. Any other detector can be plugged in by
writing a .npy of shape (17,3) = (u, v, confidence) per image.
"""
from __future__ import annotations

import numpy as np
import torch

COCO17 = ["nose", "left_eye", "right_eye", "left_ear", "right_ear", "left_shoulder", "right_shoulder",
          "left_elbow", "right_elbow", "left_wrist", "right_wrist", "left_hip", "right_hip",
          "left_knee", "right_knee", "left_ankle", "right_ankle"]

# COCO index -> ("joint", smplx joint index) or ("vertex", smplx vertex index)
# Face points use the SMPL-X landmark vertex ids from the `smplx` package (vertex_ids['smplx']).
COCO_TO_SMPLX = {
    0: ("vertex", 9120), 1: ("vertex", 9448), 2: ("vertex", 9929), 3: ("vertex", 6), 4: ("vertex", 616),
    5: ("joint", 16), 6: ("joint", 17), 7: ("joint", 18), 8: ("joint", 19), 9: ("joint", 20), 10: ("joint", 21),
    11: ("joint", 1), 12: ("joint", 2), 13: ("joint", 4), 14: ("joint", 5), 15: ("joint", 7), 16: ("joint", 8),
}
try:  # prefer the ids shipped with the installed smplx package
    from smplx.vertex_ids import vertex_ids as _vid

    _s = _vid["smplx"]
    COCO_TO_SMPLX.update({0: ("vertex", _s["nose"]), 1: ("vertex", _s["leye"]), 2: ("vertex", _s["reye"]),
                          3: ("vertex", _s["lear"]), 4: ("vertex", _s["rear"])})
except Exception:
    pass

# SMPL-X hip joints sit higher/inside the COCO hip annotation -> lower weight (SMPLify practice)
COCO_WEIGHTS = np.array([0.5, 0.5, 0.5, 0.5, 0.5, 1, 1, 1, 1, 1, 1, 0.3, 0.3, 1, 1, 1, 1], np.float32)


def smplx_to_coco(joints: torch.Tensor, vertices: torch.Tensor) -> torch.Tensor:
    """joints (B,J,3), vertices (B,V,3) -> (B,17,3) points matching COCO-17."""
    pts = []
    for i in range(17):
        kind, idx = COCO_TO_SMPLX[i]
        pts.append(joints[:, idx] if kind == "joint" else vertices[:, idx])
    return torch.stack(pts, 1)


def bbox_from_mask(mask: np.ndarray, pad: float = 0.1):
    ys, xs = np.nonzero(mask > 0)
    x0, x1, y0, y1 = float(xs.min()), float(xs.max()), float(ys.min()), float(ys.max())
    w, h = x1 - x0, y1 - y0
    return [float(max(0.0, x0 - pad * w)), float(max(0.0, y0 - pad * h)), float(w * (1 + 2 * pad)), float(h * (1 + 2 * pad))]  # x,y,w,h


class ViTPoseDetector:
    def __init__(self, model_id: str = "usyd-community/vitpose-base-simple", device: str = "cuda"):
        from transformers import AutoProcessor, VitPoseForPoseEstimation

        self.device = device if torch.cuda.is_available() else "cpu"
        self.proc = AutoProcessor.from_pretrained(model_id)
        self.model = VitPoseForPoseEstimation.from_pretrained(model_id).to(self.device).eval()

    @torch.no_grad()
    def __call__(self, image: np.ndarray, mask: np.ndarray) -> np.ndarray:
        from PIL import Image

        box = bbox_from_mask(mask)
        inputs = self.proc(Image.fromarray(image), boxes=[[box]], return_tensors="pt").to(self.device)
        out = self.model(**inputs)
        res = self.proc.post_process_pose_estimation(out, boxes=[[box]])[0][0]
        kp = res["keypoints"].cpu().numpy()
        sc = res["scores"].cpu().numpy()
        return np.concatenate([kp, sc[:, None]], 1).astype(np.float32)  # (17,3)
