"""Fitur Gaussian dengan penghalusan seluruh citra. Tidak dievaluasi di paper."""

import cv2
import numpy as np


def extract_feature_b(
    image_gray: np.ndarray,
    coords: np.ndarray,
    block_size: int = 16,
    sigma: float = 1.0,
    g_samples: int = 4,
) -> np.ndarray:
    """Haluskan seluruh citra dengan Gaussian, lalu ambil sampel teratur di tiap blok."""
    if not np.isfinite(sigma) or sigma <= 0 or not 1 <= g_samples <= block_size:
        raise ValueError("positive sigma and 1 <= g_samples <= B required")
    blurred = cv2.GaussianBlur(image_gray, (0, 0), sigmaX=sigma, sigmaY=sigma)
    step = block_size // g_samples

    features = np.empty((len(coords), g_samples * g_samples), dtype=np.float32)
    for i, (y, x) in enumerate(coords):
        patch = blurred[y : y + block_size : step, x : x + block_size : step]
        features[i] = patch[:g_samples, :g_samples].ravel()
    return features
