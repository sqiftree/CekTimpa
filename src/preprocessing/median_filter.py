"""Prafilter median."""

import cv2
import numpy as np


def apply_median_prefilter(image: np.ndarray, ksize: int = 3) -> np.ndarray:
    """Terapkan filter median berukuran ``ksize`` × ``ksize``.

    Rujukan: paper sec:prep; Gonzalez & Woods (2018).
    """
    return cv2.medianBlur(image, ksize)
