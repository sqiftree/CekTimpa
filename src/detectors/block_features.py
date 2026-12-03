"""Pemilih algoritma ekstraksi fitur blok berdasarkan nama fitur."""

from typing import Any

import numpy as np

from ..features import (
    extract_feature_a,
    extract_feature_b,
    extract_feature_b_local,
    extract_feature_c,
    extract_feature_d,
    extract_feature_dct,
    extract_feature_dct_bilateral,
    extract_feature_h,
)
from ..preprocessing import compute_bilateral_multiscale_detail


def _dct_bilateral_features(
    blocks: np.ndarray,
    coords: np.ndarray,
    gray_image: np.ndarray,
    block_size: int,
    config: dict[str, Any],
) -> np.ndarray:
    detail = compute_bilateral_multiscale_detail(
        gray_image,
        d=int(config.get("bilateral_d", 3)),
        sigma_space=float(config.get("bilateral_sigma_s", 1.0)),
        sigma_color=float(config.get("bilateral_sigma_r", 25.5)),
    )
    detail_blocks = np.stack([detail[y : y + block_size, x : x + block_size] for y, x in coords])
    return extract_feature_dct_bilateral(
        blocks, detail_blocks, p_ratio=float(config.get("p_ratio", 0.25))
    )


def _gaussian_features(
    blocks: np.ndarray,
    coords: np.ndarray,
    gray_image: np.ndarray,
    block_size: int,
    config: dict[str, Any],
) -> np.ndarray:
    context = config.get("gaussian_context", "block")
    sigma = float(config.get("gaussian_sigma", 1.0))
    samples = int(config.get("g_samples", 4))
    if context == "block":
        return extract_feature_b_local(blocks, sigma=sigma, g_samples=samples)
    if context == "image":
        return extract_feature_b(
            gray_image, coords, block_size=block_size, sigma=sigma, g_samples=samples
        )
    raise ValueError("gaussian_context must be block or image")


def extract_block_features(
    feature_type: str,
    blocks: np.ndarray,
    coords: np.ndarray,
    gray_image: np.ndarray | None,
    block_size: int,
    config: dict[str, Any],
) -> np.ndarray:
    """Hitung vektor fitur blok untuk satu jenis fitur.

    Fitur paper: ``"A"`` (rerata sub-blok, ``g_sub``), ``"B"`` dengan
    ``gaussian_context="block"`` (GS, ``gaussian_sigma`` dan ``g_samples``), dan
    ``"DCT"`` (``n_coeffs``, ``include_dc``). ``"C"``, ``"D"``, ``"H"``,
    ``"DCT_BILATERAL"``, dan GS dengan konteks ``"image"`` tidak dievaluasi di paper.

    Args:
        feature_type: Nama fitur dalam huruf kapital.
        blocks: Blok keabuan berdimensi (N, B, B).
        coords: Koordinat (y, x) blok berdimensi (N, 2).
        gray_image: Citra keabuan utuh; hanya dipakai oleh ``"DCT_BILATERAL"`` dan GS
            dengan konteks ``"image"``, jadi boleh ``None`` untuk fitur lain.
        block_size: Sisi blok B.
        config: Parameter fitur; kunci yang tidak ada memakai nilai bawaan.

    Returns:
        Vektor fitur ``float32`` berdimensi (N, D).

    Raises:
        ValueError: Bila jenis fitur atau ``gaussian_context`` tidak dikenal.
    """
    if feature_type == "DCT_BILATERAL":
        return _dct_bilateral_features(blocks, coords, gray_image, block_size, config)
    if feature_type == "DCT":
        return extract_feature_dct(
            blocks,
            n_coeffs=int(config.get("n_coeffs", 16)),
            include_dc=bool(config.get("include_dc", False)),
        )
    if feature_type == "A":
        return extract_feature_a(blocks, g_sub=int(config.get("g_sub", 4)))
    if feature_type == "B":
        return _gaussian_features(blocks, coords, gray_image, block_size, config)
    if feature_type == "C":
        return extract_feature_c(
            blocks,
            low_freq_l=int(config.get("low_freq_l", 4)),
            normalize=bool(config.get("fft_normalize", False)),
        )
    if feature_type == "D":
        return extract_feature_d(
            blocks,
            radial_bins=int(config.get("radial_bins", block_size // 2)),
            normalize=bool(config.get("fft_normalize", False)),
        )
    if feature_type == "H":
        return extract_feature_h(blocks)
    raise ValueError(f"Tipe fitur '{feature_type}' tidak dikenali.")
