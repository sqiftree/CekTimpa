"""Filter bilateral. Tidak dievaluasi di paper."""

import cv2
import numpy as np


def apply_bilateral_filter(
    image: np.ndarray,
    d: int = 3,
    sigma_color: float = 25.5,
    sigma_space: float = 1.0,
) -> np.ndarray:
    """Haluskan citra dengan filter bilateral (Kaplan dkk., 2020)."""
    return cv2.bilateralFilter(
        image,
        d=int(d),
        sigmaColor=float(sigma_color),
        sigmaSpace=float(sigma_space),
    )
