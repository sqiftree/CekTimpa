"""Ekstraksi garis tepi wilayah pada mask biner."""

import cv2
import numpy as np


def extract_boundary(mask: np.ndarray) -> np.ndarray:
    """Hitung garis tepi ``β(A) = A − (A ⊖ SE)`` dengan elemen struktur persegi 3 × 3.

    Args:
        mask: Mask ``uint8`` bernilai 0 atau 255.

    Returns:
        Mask garis tepi ``uint8`` dengan shape yang sama.
    """
    if np.sum(mask) == 0:
        return np.zeros_like(mask)

    se = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    eroded = cv2.erode(mask, se)
    return cv2.subtract(mask, eroded)
