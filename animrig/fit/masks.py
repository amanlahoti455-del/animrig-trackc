"""Person masks. Sources: the dataset's own mask, SAM 2 (box prompt), or rembg."""
from __future__ import annotations

import numpy as np


def load_mask(path: str) -> np.ndarray:
    from PIL import Image

    m = np.asarray(Image.open(path).convert("L"))
    return (m > 127).astype(np.uint8)


def mask_rembg(image: np.ndarray) -> np.ndarray:
    from rembg import remove

    rgba = remove(image)
    return (np.asarray(rgba)[..., 3] > 127).astype(np.uint8)


class SAM2Masker:
    """SAM 2 image predictor, prompted with a box (e.g. from a detector or rembg)."""

    def __init__(self, model_id: str = "facebook/sam2-hiera-large", device: str = "cuda"):
        from sam2.sam2_image_predictor import SAM2ImagePredictor

        self.pred = SAM2ImagePredictor.from_pretrained(model_id, device=device)

    def __call__(self, image: np.ndarray, box_xyxy) -> np.ndarray:
        import torch

        with torch.inference_mode():
            self.pred.set_image(image)
            masks, scores, _ = self.pred.predict(box=np.asarray(box_xyxy)[None], multimask_output=False)
        return (masks[0] > 0).astype(np.uint8)


def get_mask(source: str, image: np.ndarray | None = None, path: str | None = None, sam=None) -> np.ndarray:
    if source == "dataset":
        return load_mask(path)
    if source == "rembg":
        return mask_rembg(image)
    if source == "sam2":
        coarse = mask_rembg(image)
        ys, xs = np.nonzero(coarse)
        return (sam or SAM2Masker())(image, [xs.min(), ys.min(), xs.max(), ys.max()])
    raise ValueError(source)
