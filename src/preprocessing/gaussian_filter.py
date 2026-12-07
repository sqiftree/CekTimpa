"""Prafilter Gaussian."""

import cv2
import numpy as np


def apply_gaussian_prefilter(image: np.ndarray, sigma: float = 1.0) -> np.ndarray:
    """Haluskan citra dengan kernel Gaussian.

    Rujukan: paper eq:gaussian.
    """
    return cv2.GaussianBlur(image, (0, 0), sigmaX=sigma, sigmaY=sigma)
