"""Prafilter Gaussian."""

import cv2
import numpy as np


def apply_gaussian_prefilter(image: np.ndarray, sigma: float = 1.0) -> np.ndarray:
    """Haluskan citra dengan kernel Gaussian.

    Ukuran kernel dihitung OpenCV dari ``sigma`` (argumen ukuran ``(0, 0)``), dengan
    tepi ``BORDER_REFLECT_101`` bawaan OpenCV.

    Args:
        image: Citra keabuan atau RGB.
        sigma: Simpangan baku kernel pada sumbu x dan y.

    Returns:
        Citra hasil penghalusan dengan tipe yang sama.
    """
    return cv2.GaussianBlur(image, (0, 0), sigmaX=sigma, sigmaY=sigma)
