"""Metrik tingkat piksel antara mask prediksi dan mask ground truth."""

import numpy as np
from numpy.typing import ArrayLike

from .binary import _binary_metrics


def prepare_ground_truth_mask(mask: ArrayLike, jpeg: bool = False) -> np.ndarray:
    """Validasi mask ground truth biner, atau ambangkan mask JPEG yang lossy."""
    mask = np.asarray(mask)
    if mask.ndim != 2:
        raise ValueError("mask must be a grayscale image")
    if jpeg:
        return np.where(mask >= 128, 255, 0).astype(np.uint8)
    if not np.isin(mask, [0, 255]).all():
        raise ValueError("mask must be binary 0/255")
    return mask.astype(np.uint8, copy=False)


def calculate_pixel_metrics(pred_mask: ArrayLike, gt_mask: ArrayLike) -> dict[str, int | float]:
    """Hitung precision, recall, F1, dan metrik lain per piksel.

    Rujukan: paper eq:pr, eq:f1.
    """
    return _binary_metrics(pred_mask, gt_mask)
