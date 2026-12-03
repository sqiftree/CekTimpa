"""Gambar pasangan keypoint yang cocok di dalam satu citra."""

from collections.abc import Sequence

import cv2
import numpy as np


def _draw_self_matches(
    image: np.ndarray,
    keypoints: Sequence[cv2.KeyPoint],
    matches: Sequence[cv2.DMatch],
    max_lines: int = 250,
    src_color: tuple[int, int, int] = (255, 60, 0),
    dst_color: tuple[int, int, int] = (0, 220, 50),
    line_color: tuple[int, int, int] = (255, 200, 0),
) -> np.ndarray:
    """Gambar garis antarpasangan keypoint dan titik di kedua ujungnya.

    Bila pasangan lebih dari ``max_lines``, hanya tiap pasangan ke-k yang digambar.
    Warna ujung hanya membedakan ``queryIdx`` dan ``trainIdx``; tidak menunjukkan
    mana sumber dan mana salinan.

    Args:
        image: Citra RGB.
        keypoints: Keypoint.
        matches: Pasangan yang akan digambar.
        max_lines: Batas kira-kira jumlah garis.
        src_color: Warna titik ``queryIdx``.
        dst_color: Warna titik ``trainIdx``.
        line_color: Warna garis penghubung.

    Returns:
        Salinan citra dengan pasangan tergambar.
    """
    vis = image.copy()
    if not matches:
        return vis

    step = max(1, int(np.ceil(len(matches) / max_lines)))

    # Garis digambar lebih dulu supaya titik berada di atasnya.
    for m in matches[::step]:
        pt1 = tuple(map(int, keypoints[m.queryIdx].pt))
        pt2 = tuple(map(int, keypoints[m.trainIdx].pt))
        cv2.line(vis, pt1, pt2, line_color, 1, cv2.LINE_AA)

    for m in matches[::step]:
        pt1 = tuple(map(int, keypoints[m.queryIdx].pt))
        pt2 = tuple(map(int, keypoints[m.trainIdx].pt))
        cv2.circle(vis, pt1, 4, src_color, -1)
        cv2.circle(vis, pt2, 4, dst_color, -1)

    return vis
