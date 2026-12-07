"""Ekspor lama untuk dua varian fitur Gaussian (per citra dan per blok)."""

from .feature_b_image import extract_feature_b
from .feature_b_local import extract_feature_b_local

__all__ = ["extract_feature_b", "extract_feature_b_local"]
