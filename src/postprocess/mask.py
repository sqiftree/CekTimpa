"""Pembentukan dan pembersihan mask deteksi biner dari pasangan blok."""

from collections.abc import Sequence

import cv2
import numpy as np


def _paint_pairs(
    mask: np.ndarray, matched_pairs: Sequence[Sequence[int]], coords: np.ndarray, block_size: int
) -> None:
    for idx_a, idx_b in matched_pairs:
        ya, xa = coords[idx_a]
        yb, xb = coords[idx_b]
        mask[ya : ya + block_size, xa : xa + block_size] = 255
        mask[yb : yb + block_size, xb : xb + block_size] = 255


def _close_and_open(mask: np.ndarray) -> np.ndarray:
    """Closing 5 × 5 menyambung blok berdekatan, opening 3 × 3 membuang titik terisolasi."""
    k_close = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_close)
    k_open = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, k_open)


def _fill_holes(mask: np.ndarray) -> None:
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(mask, contours, -1, 255, -1)


def remove_small_components(mask: np.ndarray, area_min: int) -> np.ndarray:
    """Buang komponen terhubung (konektivitas 8) yang luasnya kurang dari ``area_min``.

    Args:
        mask: Mask ``uint8`` bernilai 0 atau 255.
        area_min: Luas minimum komponen dalam piksel.

    Returns:
        Mask baru ``uint8`` yang hanya berisi komponen cukup besar, bernilai 0 atau 255.
    """
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    clean_mask = np.zeros_like(mask)
    for i in range(1, num_labels):
        if stats[i, cv2.CC_STAT_AREA] >= area_min:
            clean_mask[labels == i] = 255
    return clean_mask


def build_detection_mask(
    image_shape: tuple[int, ...],
    matched_pairs: Sequence[Sequence[int]],
    coords: np.ndarray,
    block_size: int = 16,
    area_min: int = 100,
) -> np.ndarray:
    """Tandai blok semua pasangan, lalu bersihkan mask dengan morfologi dan luas minimum.

    Urutannya: tandai kedua blok tiap pasangan, closing 5 × 5, opening 3 × 3, isi
    lubang di dalam kontur luar, lalu buang komponen terhubung yang luasnya kurang
    dari ``area_min``.

    Paper memakai A_min = 300 piksel, di bawah komponen ground truth terkecil (320 piksel)
    pada data penyetelan. Gagasan luas minimum mengikuti Christlein dkk. (2012).

    Args:
        image_shape: Shape citra; hanya (H, W) yang dipakai.
        matched_pairs: Pasangan indeks blok ``(i, j)``.
        coords: Koordinat (y, x) blok berdimensi (N, 2).
        block_size: Sisi blok B.
        area_min: Luas minimum komponen A_min dalam piksel.

    Returns:
        Mask ``uint8`` berdimensi (H, W) bernilai 0 atau 255.
    """
    h, w = image_shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    if not matched_pairs:
        return mask

    _paint_pairs(mask, matched_pairs, coords, block_size)
    mask = _close_and_open(mask)
    _fill_holes(mask)
    return remove_small_components(mask, area_min)
