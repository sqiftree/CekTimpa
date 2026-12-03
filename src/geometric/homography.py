"""Estimasi homografi planar dengan RANSAC. Opsi eksperimental, tidak dipakai di paper."""

import cv2
import numpy as np


def estimate(
    source: np.ndarray, target: np.ndarray, reprojection_error: float
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Cocokkan homografi dari ``source`` ke ``target``."""
    return cv2.findHomography(
        source, target, cv2.RANSAC, reprojection_error, maxIters=4000, confidence=0.995
    )
