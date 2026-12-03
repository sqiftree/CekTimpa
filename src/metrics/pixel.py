"""Metrik tingkat piksel antara mask prediksi dan mask ground truth."""

import numpy as np
from numpy.typing import ArrayLike

from .binary import _binary_metrics


def prepare_ground_truth_mask(mask: ArrayLike, jpeg: bool = False) -> np.ndarray:
    """Validasi mask ground truth biner, atau ambangkan mask JPEG yang lossy.

    Args:
        mask: Mask keabuan dua dimensi.
        jpeg: Bila True, piksel >= 128 menjadi 255 dan sisanya 0, untuk membuang
            artefak kompresi.

    Returns:
        Mask ``uint8`` bernilai 0 atau 255.

    Raises:
        ValueError: Bila mask bukan dua dimensi, atau bukan JPEG dan tidak biner 0/255.
    """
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

    Mask acuan boleh memuat wilayah sumber dan salinan sekaligus, atau hanya salinan;
    keduanya dihitung dengan cara yang sama.

    Args:
        pred_mask: Mask prediksi; piksel bukan nol dianggap terdeteksi.
        gt_mask: Mask ground truth dengan shape yang sama.

    Returns:
        Kamus metrik dari matriks konfusi piksel (lihat ``_binary_metrics``).
    """
    return _binary_metrics(pred_mask, gt_mask)
