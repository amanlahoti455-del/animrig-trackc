"""animrig: single-image clothed human -> animation-ready (re-posable) mesh.

Track C of Problem Statement 1 (Monocular 3D Human Uplifting).

Pipeline (see docs/ARCHITECTURE.md):
    baseline reconstruction (ECON / LHM)  ->  SMPL-X fit refinement
    -> skinning-weight transfer (NN baseline or robust inpainting)
    -> re-posing (LBS or DQS) -> penetration fix + joint smoothing
    -> evaluation against 4D-Dress target-frame scans.
"""

__version__ = "0.1.0"
