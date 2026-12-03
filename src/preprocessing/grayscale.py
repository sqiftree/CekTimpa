"""Pemilih metode konversi keabuan."""

import numpy as np

from .hsi import rgb_to_hsi
from .intensity import to_intensity_grayscale
from .luminance import to_luminance_grayscale


def to_grayscale(image_rgb: np.ndarray, method: str = "intensity") -> np.ndarray:
    """Ubah citra RGB menjadi keabuan dengan metode yang dipilih.

    Args:
        image_rgb: Citra RGB (H, W, 3) atau keabuan (H, W).
        method: ``"intensity"`` untuk rerata tiga kanal; nilai lain memakai luminans
            BT.601.

    Returns:
        Citra keabuan ``uint8`` berdimensi (H, W).
    """
    if method == "intensity":
        return to_intensity_grayscale(image_rgb)
    return to_luminance_grayscale(image_rgb)


__all__ = ["to_grayscale", "rgb_to_hsi", "to_intensity_grayscale", "to_luminance_grayscale"]
