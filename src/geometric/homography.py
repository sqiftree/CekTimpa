"""Estimasi homografi planar dengan RANSAC. Opsi eksperimental, tidak dipakai di paper."""

import cv2
import numpy as np


def estimate(
    source: np.ndarray, target: np.ndarray, reprojection_error: float
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Cocokkan homografi dari ``source`` ke ``target``.

    Args:
        source: Titik asal ``float32`` berdimensi (N, 2).
        target: Titik tujuan ``float32`` berdimensi (N, 2).
        reprojection_error: Ambang galat reproyeksi RANSAC dalam piksel.

    Returns:
        Tuple ``(matrix, inliers)``: matriks 3 × 3 (atau ``None`` bila gagal) dan
        penanda inlier berdimensi (N, 1).
    """
    return cv2.findHomography(
        source, target, cv2.RANSAC, reprojection_error, maxIters=4000, confidence=0.995
    )
