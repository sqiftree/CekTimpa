"""Detektor copy-move SIFT + FLANN + RANSAC (Amerini dkk., 2011).

Diadaptasi dari branch alternate (2a8d920): keypoint yang bisa diatur, gambar tiap
tahap, dan mask yang mengikuti skala keypoint. Verifikasi geometri memakai banyak
model RANSAC; model similarity adalah bawaan, homografi planar adalah opsi
eksperimental.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

from ..geometric import verify_geometric_pairs
from ..postprocess import extract_boundary
from ..utils import create_overlay
from .base import BaseDetectionResult, BaseDetector, _as_rgb_uint8
from .keypoint_mask import _build_sift_mask
from .keypoint_visualization import _draw_self_matches
from .transform_description import _classify_transform


@dataclass
class SIFTDetectionResult(BaseDetectionResult):
    """Hasil deteksi SIFT, termasuk gambar tiap tahap pipeline untuk penjelasan di aplikasi.

    Attributes:
        step1_keypoints_img: Keypoint yang terdeteksi.
        step2_candidates_img: Pasangan setelah uji rasio Lowe.
        step3_spatial_img: Pasangan setelah filter jarak spasial.
        step4_ransac_img: Pasangan inlier RANSAC.
        n_keypoints: Jumlah keypoint.
        n_candidates: Jumlah pasangan setelah uji rasio.
        n_spatial: Jumlah pasangan setelah filter jarak spasial.
        n_inliers: Jumlah pasangan inlier yang lolos verifikasi geometri.
        pairs: Pasangan indeks keypoint inlier.
        shifts: Median pergeseran (dy, dx) tiap model yang diterima.
        models: Matriks transformasi 3 × 3 tiap model yang diterima.
        homography: Matriks model pertama, atau ``None``.
        transform_type: Deskripsi jenis transformasi model pertama.
    """

    step1_keypoints_img: np.ndarray | None = None
    step2_candidates_img: np.ndarray | None = None
    step3_spatial_img: np.ndarray | None = None
    step4_ransac_img: np.ndarray | None = None

    n_keypoints: int = 0
    n_candidates: int = 0
    n_spatial: int = 0
    n_inliers: int = 0
    pairs: list[tuple[int, int]] = field(default_factory=list)
    shifts: np.ndarray = field(default_factory=lambda: np.empty((0, 2), dtype=np.int32))
    models: list[np.ndarray] = field(default_factory=list)
    homography: np.ndarray | None = None
    transform_type: str = "—"

    @property
    def total_matches(self) -> int:
        """Jumlah pasangan inlier."""
        return self.n_inliers


class SIFTDetector(BaseDetector):
    """Detektor SIFT dengan konfigurasi bawaan yang bisa ditimpa per panggilan."""

    def __init__(self, default_config: dict[str, Any] | None = None):
        self.default_config = default_config or {}

    def detect(
        self, image: np.ndarray, config: dict[str, Any] | None = None
    ) -> SIFTDetectionResult:
        """Jalankan ``detect_copymove_sift`` dengan ``default_config`` ditimpa ``config``."""
        cfg = {**self.default_config, **(config or {})}
        return detect_copymove_sift(image, cfg)


@dataclass(frozen=True)
class _SiftConfig:
    ratio: float
    d_min: float
    min_inliers: int
    kp_radius: int
    area_min: int
    model: str
    reprojection: float
    max_models: int


def _read_config(cfg: dict[str, Any]) -> _SiftConfig:
    ratio = float(cfg.get("ratio_threshold", 0.75))
    d_min = float(cfg.get("d_min", 30))
    min_inliers = int(cfg.get("min_inliers", 6))
    kp_radius = int(cfg.get("kp_radius", 10))
    area_min = int(cfg.get("area_min", 100))
    model = cfg.get("geometry_model", "similarity")
    reprojection = float(cfg.get("ransac_threshold", 3))
    max_models = int(cfg.get("max_ransac_iter", 8))
    if not 0 < ratio < 1 or d_min < 0 or min_inliers < 4 or kp_radius < 1 or area_min < 0:
        raise ValueError("invalid ratio, distance, inlier, radius or area threshold")
    if model not in {"similarity", "homography"} or reprojection <= 0 or max_models < 1:
        raise ValueError("invalid geometric verification parameters")
    return _SiftConfig(
        ratio=ratio,
        d_min=d_min,
        min_inliers=min_inliers,
        kp_radius=kp_radius,
        area_min=area_min,
        model=model,
        reprojection=reprojection,
        max_models=max_models,
    )


def _ratio_test(
    raw_matches: list, points: np.ndarray, d_min: float, ratio: float
) -> list[cv2.DMatch]:
    """Uji rasio Lowe pada tetangga yang jaraknya paling sedikit ``max(d_min, 1)`` piksel.

    Tetangga yang terlalu dekat dibuang sebelum uji rasio, supaya orientasi SIFT ganda
    pada lokasi yang sama tidak menjadi tetangga terdekat. Akibatnya filter jarak
    spasial sudah termasuk di sini. Tiap pasangan tak berarah hanya diambil sekali.
    """
    min_dist_sq = max(d_min, 1.0) ** 2
    accepted, seen = [], set()
    for group in raw_matches:
        indices = np.fromiter((m.trainIdx for m in group), dtype=np.int32)
        delta = points[indices] - points[group[0].queryIdx]
        eligible = np.einsum("ij,ij->i", delta, delta) >= min_dist_sq
        others = [
            m for m, keep in zip(group, eligible, strict=True) if keep and m.queryIdx != m.trainIdx
        ]
        if len(others) < 2:
            continue
        best, second = others[:2]
        if second.distance <= 1e-6 or best.distance >= ratio * second.distance:
            continue
        pair = tuple(sorted((best.queryIdx, best.trainIdx)))
        if pair in seen:
            continue
        seen.add(pair)
        accepted.append(best)
    return accepted


def _match_and_verify(
    result: SIFTDetectionResult,
    image: np.ndarray,
    keypoints: tuple,
    descriptors: np.ndarray,
    cfg: dict[str, Any],
    settings: _SiftConfig,
    timings: dict[str, float],
) -> None:
    """Pencocokan FLANN, uji rasio, verifikasi RANSAC, dan mask; mengisi ``result``."""
    t = time.perf_counter()
    # Indeks KD-tree FLANN dibangun secara acak dengan RNG global OpenCV, jadi hasil
    # bisa berbeda antarpanggilan dalam satu proses kecuali cv2.setRNGSeed dipanggil.
    matcher = cv2.FlannBasedMatcher(
        dict(algorithm=1, trees=int(cfg.get("flann_trees", 5))),
        dict(checks=int(cfg.get("flann_checks", 64))),
    )
    raw = matcher.knnMatch(descriptors, descriptors, k=min(64, len(keypoints)))
    timings["L3_matching_ms"] = (time.perf_counter() - t) * 1000

    t = time.perf_counter()
    points = np.float32([kp.pt for kp in keypoints])
    candidates = _ratio_test(raw, points, settings.d_min, settings.ratio)
    result.n_candidates = len(candidates)
    result.n_spatial = len(candidates)
    result.step2_candidates_img = _draw_self_matches(image, keypoints, candidates)
    result.step3_spatial_img = _draw_self_matches(image, keypoints, candidates)
    timings["L4_filter_ms"] = (time.perf_counter() - t) * 1000

    t = time.perf_counter()
    pairs, shifts, models = verify_geometric_pairs(
        [(m.queryIdx, m.trainIdx) for m in candidates],
        points,
        settings.min_inliers,
        settings.reprojection,
        settings.max_models,
        settings.model,
    )
    result.pairs, result.shifts, result.models = pairs, shifts, models
    result.n_inliers = len(pairs)
    result.homography = models[0] if models else None
    result.transform_type = _classify_transform(result.homography)
    inliers = [cv2.DMatch(i, j, 0) for i, j in pairs]
    result.step4_ransac_img = _draw_self_matches(image, keypoints, inliers)
    timings["L5_ransac_ms"] = (time.perf_counter() - t) * 1000

    t = time.perf_counter()
    result.mask = _build_sift_mask(
        image.shape, keypoints, inliers, settings.kp_radius, settings.area_min
    )
    result.boundary = extract_boundary(result.mask)
    result.overlay = create_overlay(image, result.mask, result.boundary)
    result.is_forged = bool(models and np.any(result.mask))
    timings["L6_mask_ms"] = (time.perf_counter() - t) * 1000


def detect_copymove_sift(
    image: np.ndarray, config: dict[str, Any] | None = None
) -> SIFTDetectionResult:
    """Deteksi copy-move dengan SIFT, FLANN, uji rasio Lowe, dan RANSAC.

    Mask menandai lingkungan keypoint inlier (lingkaran berjari-jari paling sedikit
    ``kp_radius`` atau setengah ukuran keypoint), bukan segmentasi objek penuh.

    SIFT dengan 3 lapisan per oktaf dan σ = 1,6 mengikuti Lowe (2004); r paper dipilih
    dari {0,6; 0,7; 0,8} di sekitar r = 0,8 Lowe (2004). Pencocokan memakai FLANN (Muja &
    Lowe, 2009) dan verifikasi RANSAC (Fischler & Bolles, 1981). Ambang kontras 0,015 dan
    ambang tepi 8 lebih longgar dari bawaan OpenCV (0,04; 10) agar keypoint muncul di
    daerah berkontras rendah (Christlein dkk., 2012).

    Args:
        image: Citra RGB (H, W, 3) atau keabuan (H, W) bertipe ``uint8``.
        config: Parameter. Kunci utama: ``ratio_threshold``, ``min_inliers``,
            ``d_min``, ``area_min``, ``kp_radius``, ``contrast_threshold``,
            ``edge_threshold``, ``n_octave_layers``, ``sigma``, ``n_features``,
            ``geometry_model``, ``ransac_threshold``, ``max_ransac_iter``. Kunci yang
            tidak ada memakai nilai bawaan.

    Returns:
        Hasil deteksi beserta jumlah keypoint, kandidat, dan inlier, model geometri,
        serta gambar tiap tahap.

    Raises:
        ValueError: Bila citra atau parameter tidak valid.
    """
    image = _as_rgb_uint8(image)
    cfg = config or {}
    settings = _read_config(cfg)
    start = time.perf_counter()
    timings: dict[str, float] = {}

    t = time.perf_counter()
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    timings["L1_grayscale_ms"] = (time.perf_counter() - t) * 1000

    t = time.perf_counter()
    sift = cv2.SIFT_create(
        nfeatures=int(cfg.get("n_features", 4000)),
        nOctaveLayers=int(cfg.get("n_octave_layers", 3)),
        contrastThreshold=float(cfg.get("contrast_threshold", 0.015)),
        edgeThreshold=float(cfg.get("edge_threshold", 8)),
        sigma=float(cfg.get("sigma", 1.6)),
    )
    keypoints, descriptors = sift.detectAndCompute(gray, None)
    timings["L2_sift_ms"] = (time.perf_counter() - t) * 1000

    result = SIFTDetectionResult(
        mask=np.zeros(gray.shape, np.uint8),
        boundary=np.zeros(gray.shape, np.uint8),
        overlay=image.copy(),
        is_forged=False,
        timings=timings,
        n_keypoints=len(keypoints),
        step1_keypoints_img=cv2.drawKeypoints(
            image, keypoints, None, flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS
        ),
        step2_candidates_img=image.copy(),
        step3_spatial_img=image.copy(),
        step4_ransac_img=image.copy(),
        metadata=dict(geometry_model=settings.model),
    )
    if descriptors is not None and len(keypoints) >= 4:
        _match_and_verify(result, image, keypoints, descriptors, cfg, settings, timings)

    timings["total_ms"] = (time.perf_counter() - start) * 1000
    result.metadata.update(
        min_inliers=settings.min_inliers,
        kp_radius=settings.kp_radius,
        area_min=settings.area_min,
        ratio_threshold=settings.ratio,
        d_min=settings.d_min,
        ransac_threshold=settings.reprojection,
        n_models=len(result.models),
    )
    return result
