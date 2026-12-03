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
    """Haluskan seluruh citra dengan Gaussian, lalu ambil sampel teratur di tiap blok.

    Berbeda dengan fitur GS, piksel di luar blok ikut memengaruhi hasil penghalusan.

    Args:
        image_gray: Citra keabuan berdimensi (H, W).
        coords: Koordinat (y, x) pojok kiri atas blok, berdimensi (N, 2).
        block_size: Sisi blok B.
        sigma: Simpangan baku kernel Gaussian.
        g_samples: Jumlah sampel per sisi; langkah sampel ``B // g_samples``.

    Returns:
        Vektor fitur ``float32`` berdimensi (N, g_samples²).

    Raises:
        ValueError: Bila ``sigma`` tidak positif atau ``g_samples`` di luar [1, B].
    """
    if not np.isfinite(sigma) or sigma <= 0 or not 1 <= g_samples <= block_size:
        raise ValueError("positive sigma and 1 <= g_samples <= B required")
    blurred = cv2.GaussianBlur(image_gray, (0, 0), sigmaX=sigma, sigmaY=sigma)
    step = block_size // g_samples

    features = np.empty((len(coords), g_samples * g_samples), dtype=np.float32)
    for i, (y, x) in enumerate(coords):
        patch = blurred[y : y + block_size : step, x : x + block_size : step]
        features[i] = patch[:g_samples, :g_samples].ravel()
    return features
