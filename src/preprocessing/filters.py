"""Pemilih prafilter spasial."""

from typing import Any

import numpy as np

from .bilateral_detail import compute_bilateral_multiscale_detail
from .bilateral_filter import apply_bilateral_filter
from .gaussian_filter import apply_gaussian_prefilter
from .median_filter import apply_median_prefilter

__all__ = [
    "apply_prefilter",
    "apply_gaussian_prefilter",
    "apply_median_prefilter",
    "apply_bilateral_filter",
    "compute_bilateral_multiscale_detail",
]


def apply_prefilter(image: np.ndarray, filter_type: str = "none", **kwargs: Any) -> np.ndarray:
    """Terapkan prafilter median atau Gaussian sebelum ekstraksi blok.

    Args:
        image: Citra ``uint8``, keabuan atau RGB.
        filter_type: ``"median"``, ``"gaussian"``, atau nilai lain untuk tanpa filter.
        **kwargs: ``ksize`` untuk median (bawaan 3) atau ``sigma`` untuk Gaussian
            (bawaan 1,0).

    Returns:
        Citra hasil filter, atau ``image`` itu sendiri bila tanpa filter.
    """
    if filter_type == "median":
        return apply_median_prefilter(image, kwargs.get("ksize", 3))
    if filter_type == "gaussian":
        return apply_gaussian_prefilter(image, kwargs.get("sigma", 1.0))
    return image
