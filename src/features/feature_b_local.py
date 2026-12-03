"""Fitur GS: sampel blok setelah penghalusan Gaussian per blok."""

import cv2
import numpy as np


def extract_feature_b_local(
    blocks: np.ndarray, sigma: float = 1.0, g_samples: int = 4
) -> np.ndarray:
    """Haluskan tiap blok dengan kernel Gaussian, lalu ambil κ × κ sampel berjarak rata.

    Penghalusan dilakukan di dalam blok saja dengan tepi ``BORDER_REFLECT_101``, jadi
    piksel di luar blok tidak memengaruhi fitur. Posisi sampel per sumbu adalah
    ``linspace(0, B - 1, κ)`` yang dipotong ke bilangan bulat, misalnya {0, 2, 4, 7}
    untuk B = 8 dan κ = 4.

    Paper memakai κ = 4 (dimensi 16, sama dengan A dan DCT) dan σ = 1,0. Nilai σ tidak
    punya acuan literatur dan dicatat sebagai keterbatasan.

    Args:
        blocks: Blok keabuan berdimensi (N, B, B).
        sigma: Simpangan baku kernel Gaussian.
        g_samples: Jumlah sampel per sisi κ.

    Returns:
        Vektor fitur ``float32`` berdimensi (N, κ²).

    Raises:
        ValueError: Bila ``sigma`` tidak positif atau ``g_samples`` di luar [1, B].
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
