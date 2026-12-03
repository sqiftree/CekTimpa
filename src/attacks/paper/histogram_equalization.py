"""Salinan lama dari `src/attacks/histogram_equalization.py`. Tidak diimpor oleh kode mana pun."""

import cv2
import numpy as np


def apply_histogram_equalization(image: np.ndarray) -> np.ndarray:
    """Ratakan histogram; untuk citra RGB hanya kanal Y (YCrCb) yang diratakan.

    Args:
        image: Citra ``uint8`` keabuan atau RGB.

    Returns:
        Citra hasil ekualisasi dengan ruang warna yang sama.
    """
    if image.ndim == 2:
        return cv2.equalizeHist(image)

    ycrcb = cv2.cvtColor(image, cv2.COLOR_RGB2YCrCb)
    ycrcb[:, :, 0] = cv2.equalizeHist(ycrcb[:, :, 0])
    return cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2RGB)
