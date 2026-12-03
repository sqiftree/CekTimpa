"""Prafilter median."""

import cv2
import numpy as np


def apply_median_prefilter(image: np.ndarray, ksize: int = 3) -> np.ndarray:
    """Terapkan filter median berukuran ``ksize`` × ``ksize``.

    Args:
        image: Citra ``uint8`` keabuan atau RGB.
        ksize: Ukuran jendela, bilangan ganjil lebih dari 1.

    Returns:
        Citra hasil filter median.
    """
    return cv2.medianBlur(image, ksize)
