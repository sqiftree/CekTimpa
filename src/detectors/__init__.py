"""Detektor copy-move: pipeline blok (A, GS, DCT) dan SIFT, beserta registri metodenya."""

from typing import Any

import numpy as np

from .base import BaseDetectionResult, BaseDetector
from .copymove_block import (
    BilateralDetector,
    BlockDetectionResult,
    BlockDetector,
    DetectionResult,
    detect_copymove_block,
)
from .copymove_sift import SIFTDetectionResult, SIFTDetector, detect_copymove_sift

__all__ = [
    "BaseDetector",
    "BaseDetectionResult",
    "BilateralDetector",
    "BlockDetectionResult",
    "BlockDetector",
    "DetectionResult",
    "SIFTDetectionResult",
    "SIFTDetector",
    "DETECTOR_REGISTRY",
    "detect_copymove",
    "detect_copymove_block",
    "detect_copymove_sift",
    "get_detector",
]

DETECTOR_REGISTRY = {
    "sift": SIFTDetector,
    "block": BlockDetector,
    "bilateral": BilateralDetector,
    "dct_bilateral": BilateralDetector,
}


def get_detector(
    method: str = "sift", default_config: dict[str, Any] | None = None
) -> BaseDetector:
    """Buat detektor dari namanya.

    Args:
        method: ``"sift"``, ``"block"``, ``"bilateral"``, atau ``"dct_bilateral"``
            (huruf besar/kecil dan spasi di tepi diabaikan).
        default_config: Konfigurasi bawaan detektor.

    Returns:
        Objek detektor.

    Raises:
        ValueError: Bila nama metode tidak dikenal.
    """
    key = method.lower().strip()
    if key not in DETECTOR_REGISTRY:
        raise ValueError(f"Unknown detector: {method}")
    return DETECTOR_REGISTRY[key](default_config=default_config)


def detect_copymove(
    image: np.ndarray, method: str = "sift", config: dict[str, Any] | None = None
) -> BaseDetectionResult:
    """Deteksi copy-move pada satu citra dengan metode yang dipilih.

    Untuk fitur blok paper, pakai ``method="block"`` dengan ``config["feature"]``
    ``"A"``, ``"B"`` (GS), atau ``"DCT"``; untuk SIFT pakai ``method="sift"``.

    Args:
        image: Citra RGB (H, W, 3) atau keabuan (H, W) bertipe ``uint8``.
        method: Nama metode untuk ``get_detector``.
        config: Parameter metode.

    Returns:
        Hasil deteksi (``DetectionResult`` atau ``SIFTDetectionResult``).
    """
    return get_detector(method).detect(image, config)
