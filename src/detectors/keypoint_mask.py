"""Mask deteksi dari lingkungan keypoint SIFT yang terverifikasi."""

from collections.abc import Sequence

import cv2
import numpy as np

from ..postprocess import remove_small_components


def _build_sift_mask(
    image_shape: tuple[int, ...],
    keypoints: Sequence[cv2.KeyPoint],
    inlier_matches: Sequence[cv2.DMatch],
    kp_radius: int = 20,
    area_min: int = 100,
) -> np.ndarray:
    """Bangun mask biner dari kedua keypoint tiap pasangan inlier RANSAC.

    Tiap keypoint digambar sebagai lingkaran terisi berjari-jari
    ``max(kp_radius, int(0,5 × ukuran keypoint))``, lalu closing elips 15 × 15
    menyambung lingkaran berdekatan, dan komponen yang lebih kecil dari ``area_min``
    dibuang.

    Args:
        image_shape: Shape citra; hanya (H, W) yang dipakai.
        keypoints: Keypoint SIFT.
        inlier_matches: Pasangan inlier; ``queryIdx`` dan ``trainIdx`` menunjuk ke
            ``keypoints``.
        kp_radius: Jari-jari lingkaran minimum dalam piksel.
        area_min: Luas minimum komponen dalam piksel.

    Returns:
        Mask ``uint8`` berdimensi (H, W) bernilai 0 atau 255.
    """
    h, w = image_shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)

    for m in inlier_matches:
        pt_q = tuple(map(int, keypoints[m.queryIdx].pt))
        pt_t = tuple(map(int, keypoints[m.trainIdx].pt))
        # KeyPoint.size adalah diameter lingkungan DoG, jadi setengahnya jari-jari.
        r_q = max(kp_radius, int(keypoints[m.queryIdx].size * 0.5))
        r_t = max(kp_radius, int(keypoints[m.trainIdx].size * 0.5))
        cv2.circle(mask, pt_q, r_q, 255, -1)
        cv2.circle(mask, pt_t, r_t, 255, -1)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    if np.any(mask > 0):
        mask = remove_small_components(mask, area_min)
    return mask
