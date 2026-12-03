"""Konversi warna RGB ke HSI. Tidak dievaluasi di paper."""

import numpy as np


def rgb_to_hsi(image_rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Ubah citra RGB menjadi komponen hue, saturasi, dan intensitas.

    Saturasi bernilai 0 bila R + G + B mendekati nol, dan penyebut hue diberi
    tambahan 1e-7 supaya tidak terjadi pembagian dengan nol saat R = G = B.

    Args:
        image_rgb: Citra RGB ``uint8`` berdimensi (H, W, 3).

    Returns:
        Tuple ``(hue, saturation, intensity)`` bertipe ``float32``, masing-masing
        dalam rentang [0, 1].
    """
    img = image_rgb.astype(np.float32) / 255.0
    r, g, b = img[:, :, 0], img[:, :, 1], img[:, :, 2]

    intensity = (r + g + b) / 3.0

    min_rgb = np.minimum(np.minimum(r, g), b)
    sum_rgb = r + g + b
    saturation = np.zeros_like(intensity)
    non_zero = sum_rgb > 1e-6
    saturation[non_zero] = 1.0 - (3.0 / sum_rgb[non_zero]) * min_rgb[non_zero]

    num = 0.5 * ((r - g) + (r - b))
    den = np.sqrt((r - g) ** 2 + (r - b) * (g - b)) + 1e-7
    theta = np.arccos(np.clip(num / den, -1.0, 1.0))

    hue = theta.copy()
    hue[b > g] = 2.0 * np.pi - hue[b > g]
    hue = hue / (2.0 * np.pi)

    return hue, saturation, intensity
