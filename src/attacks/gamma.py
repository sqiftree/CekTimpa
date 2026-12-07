"""Serangan koreksi gamma."""

import cv2
import numpy as np


def apply_gamma_correction(image: np.ndarray, gamma: float = 1.2) -> np.ndarray:
    """Terapkan transformasi pangkat ``s = 255 (r / 255)^γ`` lewat tabel pencarian.

    Rujukan: paper eq:attack_gamma.
    """
    if gamma <= 0:
        raise ValueError("gamma must be positive")
    table = np.array([((i / 255.0) ** gamma) * 255 for i in range(256)]).astype(np.uint8)
    return cv2.LUT(image, table)
