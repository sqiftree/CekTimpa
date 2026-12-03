"""Peak signal-to-noise ratio (PSNR) antara dua citra."""

import numpy as np
from numpy.typing import ArrayLike


def calculate_psnr(image_a: ArrayLike, image_b: ArrayLike, data_range: float = 255.0) -> float:
    """Hitung PSNR dalam desibel.

    Rujukan: paper sec:metric.
    """
    a, b = np.asarray(image_a), np.asarray(image_b)
    if a.shape != b.shape or a.size == 0 or data_range <= 0:
        raise ValueError("equal nonempty shapes and positive data_range required")
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("images must contain finite values")
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return float("inf") if mse == 0 else float(10 * np.log10(data_range**2 / mse))
