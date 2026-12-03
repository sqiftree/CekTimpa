"""Lapisan detail bilateral multiskala. Tidak dievaluasi di paper."""

import cv2
import numpy as np

from .bilateral_filter import apply_bilateral_filter


def compute_bilateral_multiscale_detail(
    image: np.ndarray,
    d: int = 3,
    sigma_space: float = 1.0,
    sigma_color: float = 25.5,
) -> np.ndarray:
    """Hitung lapisan detail ``D² = BF¹(I) − BF²(I)`` dari dua tingkat filter bilateral.

    Tingkat kedua diterapkan pada hasil tingkat pertama dengan ``sigma_space``
    dikali dua dan ``sigma_color`` dibagi dua.

    Args:
        image: Citra keabuan ``uint8``.
        d: Diameter lingkungan piksel untuk kedua tingkat.
        sigma_space: Simpangan baku spasial tingkat pertama.
        sigma_color: Simpangan baku intensitas tingkat pertama.

    Returns:
        Lapisan detail ``float32`` berdimensi sama dengan ``image``.
    """
    bf1 = apply_bilateral_filter(
        image,
        d=d,
        sigma_color=sigma_color,
        sigma_space=sigma_space,
    ).astype(np.float32)

    # bf1 sudah float32, jadi tingkat kedua selalu menerima bf1 yang dipotong ke uint8.
    bf2 = cv2.bilateralFilter(
        bf1.astype(np.uint8),
        d=d,
        sigmaColor=float(sigma_color / 2.0),
        sigmaSpace=float(sigma_space * 2.0),
    ).astype(np.float32)

    return bf1 - bf2
