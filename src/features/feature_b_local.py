"""Fitur GS: sampel blok setelah penghalusan Gaussian per blok."""

import cv2
import numpy as np


def extract_feature_b_local(
    blocks: np.ndarray, sigma: float = 1.0, g_samples: int = 4
) -> np.ndarray:
    """Fitur GS: blur Gaussian per blok, lalu ambil κ × κ sampel berjarak rata.

    Rujukan: paper eq:gaussian, eq:gauss_feat.
    """
    b = blocks.shape[1]
    if not np.isfinite(sigma) or sigma <= 0 or not 1 <= g_samples <= b:
        raise ValueError("positive sigma and 1 <= g_samples <= B required")
    samples = np.linspace(0, b - 1, g_samples, dtype=int)
    sample_grid = np.ix_(samples, samples)
    features = np.empty((len(blocks), g_samples**2), dtype=np.float32)
    for i, block in enumerate(blocks):
        blurred = cv2.GaussianBlur(
            block.astype(np.float32), (0, 0), sigma, borderType=cv2.BORDER_REFLECT_101
        )
        features[i] = blurred[sample_grid].ravel()
    return features
