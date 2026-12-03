"""Kontrak bersama detektor copy-move: kelas hasil, antarmuka detektor, validasi citra."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np


def _as_rgb_uint8(image: np.ndarray) -> np.ndarray:
    """Pastikan citra berupa RGB ``uint8``; citra keabuan diubah ke tiga kanal.

    Raises:
        ValueError: Bila citra kosong, bukan ``uint8``, atau bukan keabuan/RGB.
    """
    if image is None or image.size == 0 or image.dtype != np.uint8:
        raise ValueError("image must be a nonempty uint8 array")
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("image must be grayscale or RGB")
    return image


@dataclass
class BaseDetectionResult:
    """Hasil deteksi copy-move yang sama untuk detektor blok dan keypoint.

    Attributes:
        mask: Mask ``uint8`` (H, W) bernilai 255 pada wilayah terdeteksi.
        boundary: Garis tepi ``mask``, ``uint8`` (H, W).
        overlay: Citra RGB (H, W, 3) dengan wilayah terdeteksi diwarnai.
        is_forged: True bila citra terindikasi copy-move.
        timings: Durasi tiap tahap dalam milidetik.
        metadata: Informasi tambahan khusus algoritma (konfigurasi, jumlah blok, dll.).
    """

    mask: np.ndarray
    boundary: np.ndarray
    overlay: np.ndarray
    is_forged: bool
    timings: dict[str, float] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def forged_pixels_count(self) -> int:
        """Jumlah piksel yang ditandai pada ``mask``."""
        return int(np.sum(self.mask > 0))

    @property
    def forged_area_percentage(self) -> float:
        """Persentase luas wilayah terdeteksi terhadap luas citra (0 sampai 100)."""
        if self.mask.size == 0:
            return 0.0
        return float((self.forged_pixels_count / self.mask.size) * 100.0)

    @property
    def total_time_ms(self) -> float:
        """Total waktu pipeline dalam milidetik."""
        return float(self.timings.get("total_ms", 0.0))


class BaseDetector(ABC):
    """Antarmuka bersama semua detektor copy-move."""

    @abstractmethod
    def detect(
        self, image: np.ndarray, config: dict[str, Any] | None = None
    ) -> BaseDetectionResult:
        """Jalankan deteksi pada satu citra.

        Args:
            image: Citra RGB (H, W, 3) atau keabuan (H, W) bertipe ``uint8``.
            config: Parameter algoritma; kunci yang tidak ada memakai nilai bawaan.

        Returns:
            Hasil deteksi.
        """
