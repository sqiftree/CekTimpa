"""Serangan blur Gaussian."""

import cv2
import numpy as np


def apply_gaussian_blur(image: np.ndarray, sigma: float = 1.0) -> np.ndarray:
    """Haluskan citra dengan kernel Gaussian berukuran ``2⌈3σ⌉ + 1``.

    Args:
        image: Citra ``uint8``.
        sigma: Simpangan baku kernel.

    Returns:
        Citra hasil blur.
    """
    ksize = int(2 * np.ceil(3 * sigma) + 1)
    return cv2.GaussianBlur(image, (ksize, ksize), sigmaX=float(sigma), sigmaY=float(sigma))
