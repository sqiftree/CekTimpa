"""Konversi RGB ke keabuan intensitas (rerata tiga kanal)."""

import numpy as np


def to_intensity_grayscale(image_rgb: np.ndarray) -> np.ndarray:
    """Ubah citra RGB menjadi keabuan intensitas ``I = (R + G + B) / 3``.

    Rerata dihitung dalam ``float32``, dipotong ke [0, 255], lalu dipotong ke bilangan
    bulat oleh ``astype(np.uint8)`` (bukan dibulatkan ke terdekat).

    Args:
        image_rgb: Citra RGB berdimensi (H, W, 3), atau citra keabuan (H, W).

    Returns:
        Citra keabuan ``uint8`` berdimensi (H, W). Masukan dua dimensi hanya diubah
        tipenya ke ``uint8``.
    """
    if image_rgb.ndim == 2:
        return image_rgb.astype(np.uint8)
    gray = np.mean(image_rgb.astype(np.float32), axis=2)
    return np.clip(gray, 0, 255).astype(np.uint8)
