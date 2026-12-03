"""Konversi RGB ke keabuan luminans ITU-R BT.601."""

import numpy as np


def to_luminance_grayscale(image_rgb: np.ndarray) -> np.ndarray:
    """Ubah RGB menjadi luminans ``0,299 R + 0,587 G + 0,114 B``, dipotong ke uint8."""
    if image_rgb.ndim == 2:
        return image_rgb.astype(np.uint8)
    img = image_rgb.astype(np.float32)
    gray = 0.299 * img[:, :, 0] + 0.587 * img[:, :, 1] + 0.114 * img[:, :, 2]
    return np.clip(gray, 0, 255).astype(np.uint8)
