"""Estimasi transformasi similarity (rotasi, skala seragam, translasi) dengan RANSAC."""

import cv2
import numpy as np


def estimate(
    source: np.ndarray, target: np.ndarray, reprojection_error: float
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Cocokkan transformasi similarity dari ``source`` ke ``target``.

    Args:
        source: Titik asal ``float32`` berdimensi (N, 2).
        target: Titik tujuan ``float32`` berdimensi (N, 2).
        reprojection_error: Ambang galat reproyeksi RANSAC dalam piksel.

    Returns:
        Tuple ``(matrix, inliers)``: matriks 3 × 3 (atau ``None`` bila gagal) dan
        penanda inlier berdimensi (N, 1).
    """
    affine, inliers = cv2.estimateAffinePartial2D(
        source,
        target,
        method=cv2.RANSAC,
        ransacReprojThreshold=reprojection_error,
        maxIters=4000,
        confidence=0.995,
        refineIters=10,
    )
    matrix = np.vstack([affine, [0, 0, 1]]) if affine is not None else None
    return matrix, inliers
