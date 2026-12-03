"""Overlay mask deteksi di atas citra."""

import numpy as np


def create_overlay(
    image_rgb: np.ndarray, mask: np.ndarray, boundary: np.ndarray, alpha: float = 0.4
) -> np.ndarray:
    """Warnai wilayah ``mask`` dengan merah semi-transparan dan garis tepinya merah pekat.

    Args:
        image_rgb: Citra RGB ``uint8``.
        mask: Mask wilayah terdeteksi; piksel bukan nol diwarnai.
        boundary: Mask garis tepi; piksel bukan nol menjadi (255, 0, 0).
        alpha: Bobot warna merah #EF4444 pada wilayah ``mask``.

    Returns:
        Salinan citra ``uint8`` dengan overlay.
    """
    output = image_rgb.copy()

    mask_bool = mask > 0
    if np.any(mask_bool):
        color_fill = np.array([239, 68, 68], dtype=np.uint8)
        blended = (1.0 - alpha) * output[mask_bool] + alpha * color_fill
        output[mask_bool] = blended.astype(np.uint8)

    boundary_bool = boundary > 0
    if np.any(boundary_bool):
        output[boundary_bool] = [255, 0, 0]

    return output
