"""Konversi RGB ke keabuan luminans ITU-R BT.601."""

import numpy as np


def to_luminance_grayscale(image_rgb: np.ndarray) -> np.ndarray:
    """Ubah citra RGB menjadi luminans ``Y = 0,299 R + 0,587 G + 0,114 B``.

    Dihitung dalam ``float32``, dipotong ke [0, 255], lalu dipotong ke bilangan bulat
    oleh ``astype(np.uint8)``.

    Args:
        image_rgb: Citra RGB berdimensi (H, W, 3), atau citra keabuan (H, W).

    Returns:
        Citra keabuan ``uint8`` berdimensi (H, W). Masukan dua dimensi hanya diubah
        tipenya ke ``uint8``.
    """
    if image_rgb.ndim == 2:
        return image_rgb.astype(np.uint8)
    img = image_rgb.astype(np.float32)
    gray = 0.299 * img[:, :, 0] + 0.587 * img[:, :, 1] + 0.114 * img[:, :, 2]
    return np.clip(gray, 0, 255).astype(np.uint8)
