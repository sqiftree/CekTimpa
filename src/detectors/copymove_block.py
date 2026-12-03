"""Pipeline deteksi copy-move berbasis blok.

Tahapannya: keabuan dan prafilter, pembagian blok, ekstraksi fitur, pencocokan
leksikografis atau KD-tree dengan voting vektor pergeseran, lalu mask deteksi.
Mode ``feature="KP"`` (SIFT/ORB lama) tetap tersedia tetapi tidak dievaluasi di paper.
"""

import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..blocks import extract_blocks
from ..features import standardize_feature_vectors
from ..matching import match_features
from ..postprocess import build_detection_mask, extract_boundary
from ..preprocessing import apply_prefilter, to_grayscale
from ..utils import create_overlay
from .base import BaseDetectionResult, BaseDetector, _as_rgb_uint8
from .block_features import extract_block_features
from .keypoints import _detect_keypoints_conventional

FEATURE_TYPES = {"A", "B", "C", "D", "H", "DCT", "DCT_BILATERAL", "KP"}


@dataclass
class DetectionResult(BaseDetectionResult):
    """Hasil deteksi blok, ditambah pasangan blok, vektor pergeseran, dan diagnostik.

    Attributes:
        pairs: Pasangan indeks blok ``(i, j)`` milik vektor pergeseran pemenang.
        shifts: Vektor pergeseran pemenang (dy, dx), ``int32`` berdimensi (M, 2).
        diagnostics: Hitungan tambahan; hanya diisi pada mode KP.
    """

    pairs: list[tuple[int, int]] = field(default_factory=list)
    shifts: np.ndarray = field(default_factory=lambda: np.empty((0, 2), dtype=np.int32))
    diagnostics: dict[str, int] = field(default_factory=dict)

    @property
    def total_matches(self) -> int:
        """Jumlah pasangan blok yang lolos voting."""
        return len(self.pairs)


@dataclass(frozen=True)
class _BlockConfig:
    feature_type: str
    block_size: int
    stride: int
    d_min: float
    threshold_t: int
    area_min: int
    prefilter: str
    q_step: float
    eps: float
    window: int
    min_std: float
    min_grad_2d: float
    match_method: str
    shift_tol: int
    reject_collinear: bool
    scaling: str

    @property
    def effective_q_step(self) -> float:
        return 1.0 if self.scaling == "standardized" else self.q_step

    @property
    def matching_eps(self) -> float:
        # Varian alternate mendefinisikan epsilon bilateral dalam satuan koefisien
        # mentah, sedangkan pencocok di sini mengukur jarak setelah dibagi Q.
        if self.feature_type == "DCT_BILATERAL" and self.scaling == "native":
            return self.eps / self.q_step
        return self.eps


def _read_config(config: dict[str, Any]) -> _BlockConfig:
    """Baca dan validasi konfigurasi; urutan pembacaan menentukan error yang muncul."""
    feature_type = str(config.get("feature", "A")).upper()
    block_size = int(config.get("block_size", 16))
    stride = int(config.get("stride", 2))
    d_min = float(config.get("d_min", 30.0))
    threshold_t = int(config.get("threshold_t", 6 if feature_type == "KP" else 25))
    area_min = int(config.get("area_min", 60))
    prefilter = str(config.get("prefilter", "none"))
    q_step = float(config.get("q_step", 1.0))
    eps = float(config.get("eps", 3.0))
    window = int(config.get("window", 10))
    min_std = float(config.get("min_std", 0.0))
    min_grad_2d = float(config.get("min_grad_2d", 0.0))
    match_method = str(config.get("match_method", "kdtree"))
    shift_tol = int(config.get("shift_tol", 1))
    reject_collinear = bool(config.get("reject_collinear", False))

    if feature_type not in FEATURE_TYPES:
        raise ValueError(f"Tipe fitur '{feature_type}' tidak dikenali.")
    if block_size < 4 or stride < 1 or window < 1 or shift_tol < 1 or threshold_t < 1:
        raise ValueError("invalid block size, stride, window, shift tolerance or vote threshold")
    if not all(np.isfinite(v) for v in [d_min, q_step, eps, min_std, min_grad_2d]):
        raise ValueError("parameters must be finite")
    if q_step <= 0 or eps <= 0 or d_min < 0 or min_std < 0 or min_grad_2d < 0 or area_min < 0:
        raise ValueError("invalid distance, scale or area threshold")
    scaling = str(config.get("feature_scaling", "native"))
    if scaling not in {"native", "standardized"}:
        raise ValueError("feature_scaling must be native or standardized")
    if prefilter not in {"none", "gaussian", "median"}:
        raise ValueError("unknown prefilter")
    if feature_type == "A":
        g_sub = int(config.get("g_sub", 4))
        if g_sub < 1 or block_size % g_sub:
            raise ValueError("subgrid must divide block size")

    return _BlockConfig(
        feature_type=feature_type,
        block_size=block_size,
        stride=stride,
        d_min=d_min,
        threshold_t=threshold_t,
        area_min=area_min,
        prefilter=prefilter,
        q_step=q_step,
        eps=eps,
        window=window,
        min_std=min_std,
        min_grad_2d=min_grad_2d,
        match_method=match_method,
        shift_tol=shift_tol,
        reject_collinear=reject_collinear,
        scaling=scaling,
    )


def _ms(start: float, end: float) -> float:
    return (end - start) * 1000.0


def _detect_keypoint_mode(
    image: np.ndarray,
    gray: np.ndarray,
    cfg: _BlockConfig,
    config: dict[str, Any],
    metadata: dict[str, Any],
    t0: float,
    t1: float,
) -> DetectionResult:
    """Mode KP lama: pasangan keypoint SIFT/ORB diverifikasi RANSAC similarity."""
    diagnostics: dict[str, int] = {}
    t_kp0 = time.perf_counter()
    pairs, shifts, coords = _detect_keypoints_conventional(
        gray,
        block_size=cfg.block_size,
        d_min=cfg.d_min,
        threshold_t=cfg.threshold_t,
        shift_tol=max(cfg.shift_tol, 4),
        reprojection_error=float(config.get("ransac_error", 3.0)),
        diagnostics=diagnostics,
        ratio_threshold=config.get("ratio_threshold"),
        n_features=int(config.get("n_features", 4000)),
        contrast_threshold=float(config.get("contrast_threshold", 0.015)),
    )
    t_kp1 = time.perf_counter()

    mask = build_detection_mask(
        gray.shape, pairs, coords, block_size=cfg.block_size, area_min=cfg.area_min
    )
    boundary = extract_boundary(mask)
    overlay = create_overlay(image, mask, boundary)
    t_end = time.perf_counter()

    timings = {
        "preprocess_ms": _ms(t0, t1),
        "blocks_ms": 0.0,
        "features_ms": _ms(t_kp0, t_kp1),
        "matching_ms": 0.0,
        "postprocess_ms": _ms(t_kp1, t_end),
        "total_ms": _ms(t0, t_end),
    }
    return DetectionResult(
        mask=mask,
        boundary=boundary,
        overlay=overlay,
        pairs=pairs,
        shifts=shifts,
        is_forged=bool(len(pairs) > 0 and np.any(mask > 0)),
        timings=timings,
        metadata=metadata,
        diagnostics=diagnostics,
    )


def _empty_result(
    image: np.ndarray,
    shape: tuple[int, ...],
    metadata: dict[str, Any],
    n_blocks: int,
    t0: float,
    t1: float,
    t2: float,
) -> DetectionResult:
    """Hasil kosong saat blok yang lolos penyaringan kurang dari dua."""
    empty_mask = np.zeros(shape, dtype=np.uint8)
    t_end = time.perf_counter()
    return DetectionResult(
        mask=empty_mask,
        boundary=empty_mask.copy(),
        overlay=image.copy(),
        pairs=[],
        shifts=np.empty((0, 2), dtype=np.int32),
        is_forged=False,
        metadata={**metadata, "n_blocks": n_blocks, "feature_dimensions": 0},
        timings={
            "preprocess_ms": _ms(t0, t1),
            "blocks_ms": _ms(t1, t2),
            "features_ms": 0.0,
            "matching_ms": 0.0,
            "postprocess_ms": 0.0,
            "total_ms": _ms(t0, t_end),
        },
    )


def detect_copymove_block(
    image: np.ndarray, config: dict[str, Any] | None = None
) -> DetectionResult:
    """Deteksi copy-move dengan pipeline berbasis blok.

    Fitur A, GS (``feature="B"``, ``gaussian_context="block"``), dan DCT adalah metode
    paper; parameternya ada di ``experiments/paper/results/best_config.json``. Paper
    memakai ``match_method="lexsort"``, ``stride=1``, dan ``window=block_size``.

    Args:
        image: Citra RGB (H, W, 3) atau keabuan (H, W) bertipe ``uint8``.
        config: Parameter pipeline. Kunci utama: ``feature``, ``block_size``,
            ``stride``, ``min_std``, ``eps``, ``window``, ``d_min``, ``threshold_t``,
            ``match_method``, ``shift_tol``, ``area_min``, dan parameter fitur
            (``g_sub``, ``g_samples``, ``gaussian_sigma``, ``n_coeffs``). Kunci yang
            tidak ada memakai nilai bawaan.

    Returns:
        Hasil deteksi dengan mask, pasangan blok, vektor pergeseran, waktu per
        tahap, dan metadata (konfigurasi, jumlah blok, dimensi fitur).

    Raises:
        ValueError: Bila citra atau konfigurasi tidak valid.
    """
    image = _as_rgb_uint8(image)
    if config is None:
        config = {}
    cfg = _read_config(config)
    metadata = {
        "feature": cfg.feature_type,
        "config": dict(config),
        "feature_scaling": cfg.scaling,
        "effective_q_step": cfg.effective_q_step,
    }

    t0 = time.perf_counter()
    gray_method = "luminance" if cfg.feature_type == "DCT_BILATERAL" else "intensity"
    gray = apply_prefilter(to_grayscale(image, method=gray_method), cfg.prefilter)
    t1 = time.perf_counter()

    if cfg.feature_type == "KP":
        return _detect_keypoint_mode(image, gray, cfg, config, metadata, t0, t1)

    blocks, coords = extract_blocks(
        gray,
        block_size=cfg.block_size,
        stride=cfg.stride,
        min_std=cfg.min_std,
        min_grad_2d=cfg.min_grad_2d,
    )
    t2 = time.perf_counter()
    if len(blocks) < 2:
        return _empty_result(image, gray.shape, metadata, len(blocks), t0, t1, t2)

    features = extract_block_features(
        cfg.feature_type, blocks, coords, gray, cfg.block_size, config
    )
    if cfg.scaling == "standardized":
        features = standardize_feature_vectors(features)
    metadata.update(n_blocks=len(blocks), feature_dimensions=features.shape[1])
    t3 = time.perf_counter()

    pairs, shifts = match_features(
        features=features,
        coords=coords,
        q_step=cfg.effective_q_step,
        eps=cfg.matching_eps,
        window=cfg.window,
        d_min=cfg.d_min,
        threshold_t=cfg.threshold_t,
        method=cfg.match_method,
        shift_tol=cfg.shift_tol,
        reject_collinear=cfg.reject_collinear,
    )
    t4 = time.perf_counter()

    mask = build_detection_mask(
        gray.shape, pairs, coords, block_size=cfg.block_size, area_min=cfg.area_min
    )
    boundary = extract_boundary(mask)
    overlay = create_overlay(image, mask, boundary)
    t5 = time.perf_counter()

    timings = {
        "preprocess_ms": _ms(t0, t1),
        "blocks_ms": _ms(t1, t2),
        "features_ms": _ms(t2, t3),
        "matching_ms": _ms(t3, t4),
        "postprocess_ms": _ms(t4, t5),
        "total_ms": _ms(t0, t5),
    }
    return DetectionResult(
        mask=mask,
        boundary=boundary,
        overlay=overlay,
        pairs=pairs,
        shifts=shifts,
        is_forged=bool(len(pairs) > 0 and np.any(mask > 0)),
        timings=timings,
        metadata=metadata,
    )


class BlockDetector(BaseDetector):
    """Detektor blok dengan konfigurasi bawaan yang bisa ditimpa per panggilan."""

    def __init__(self, default_config: dict[str, Any] | None = None):
        self.default_config = default_config or {}

    def detect(self, image: np.ndarray, config: dict[str, Any] | None = None) -> DetectionResult:
        """Jalankan ``detect_copymove_block`` dengan ``default_config`` ditimpa ``config``."""
        return detect_copymove_block(image, {**self.default_config, **(config or {})})


class BilateralDetector(BlockDetector):
    """Detektor DCT-Bilateral (Kaplan dkk., 2020). Tidak dievaluasi di paper."""

    def detect(self, image: np.ndarray, config: dict[str, Any] | None = None) -> DetectionResult:
        """Jalankan pipeline blok dengan ``feature="DCT_BILATERAL"`` dan bawaan Kaplan."""
        cfg = {
            "block_size": 8,
            "q_step": 16.0,
            "eps": 5.0,
            "min_std": 3.0,
            "match_method": "lexsort",
            **self.default_config,
            **(config or {}),
            "feature": "DCT_BILATERAL",
        }
        return detect_copymove_block(image, cfg)


BlockDetectionResult = DetectionResult
