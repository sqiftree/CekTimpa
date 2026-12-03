"""Verifikasi pasangan keypoint dengan beberapa model geometri RANSAC berturut-turut."""

from collections.abc import Iterable

import cv2
import numpy as np

from .homography import estimate as estimate_homography
from .similarity import estimate as estimate_similarity


def _orient_pairs(pairs: Iterable[tuple[int, int]], points_xy: np.ndarray) -> list[tuple[int, int]]:
    """Pasangan unik tanpa pasangan diri, diarahkan dari titik (x, y) yang lebih kecil.

    Arah berdasarkan posisi menghindari arah sembarang dari indeks deskriptor.
    """
    unique = sorted({(min(i, j), max(i, j)) for i, j in pairs if i != j})
    oriented = []
    for i, j in unique:
        a, b = points_xy[i], points_xy[j]
        oriented.append((i, j) if tuple(a) < tuple(b) else (j, i))
    return oriented


def _has_plausible_area(source: np.ndarray, target: np.ndarray) -> bool:
    """Tolak model yang kolaps atau ekstrem: rasio luas hull target/sumber harus 0,25–4."""
    area_source = cv2.contourArea(cv2.convexHull(source))
    area_target = cv2.contourArea(cv2.convexHull(target))
    return area_source > 0 and 0.25 <= area_target / area_source <= 4.0


def _is_spread_out(points: np.ndarray, min_inliers: int) -> bool:
    """Titik harus menempati cukup banyak lokasi berbeda dan menyebar dua dimensi.

    Lokasi dibulatkan ke grid 2 piksel; sebaran diukur dari nilai eigen terkecil
    kovariansi posisi titik, bukan dari kemiripan deskriptor.
    """
    locations = np.unique(np.rint(points / 2).astype(int), axis=0)
    if len(locations) < min_inliers:
        return False
    minor = np.linalg.eigvalsh(np.cov(points.T))[0]
    return not minor < 4


def verify_geometric_pairs(
    pairs: Iterable[tuple[int, int]],
    points_xy: np.ndarray,
    min_inliers: int = 6,
    reprojection_error: float = 3.0,
    max_models: int = 8,
    model: str = "similarity",
) -> tuple[list[tuple[int, int]], np.ndarray, list[np.ndarray]]:
    """Cari hingga ``max_models`` model geometri berturut-turut dan kumpulkan inliernya.

    Tiap putaran mencocokkan satu model RANSAC pada sisa pasangan, membuang inliernya
    dari sisa pasangan, lalu menerima model bila inliernya cukup, rasio luasnya wajar,
    dan titik di kedua sisi menyebar dua dimensi pada lokasi yang berbeda.

    Args:
        pairs: Pasangan indeks titik ``(i, j)``.
        points_xy: Koordinat (x, y) semua titik, ``float32`` berdimensi (N, 2).
        min_inliers: Jumlah inlier minimum per model (minimal 4).
        reprojection_error: Ambang galat reproyeksi dalam piksel.
        max_models: Jumlah putaran RANSAC maksimum.
        model: ``"similarity"`` atau ``"homography"`` (planar, eksperimental).

    Returns:
        Tuple ``(accepted, shifts, matrices)``: pasangan inlier unik ``(i, j)`` dengan
        ``i < j`` terurut, median pergeseran (dy, dx) ``int32`` tiap model (bukan
        parameter transformasi), dan matriks 3 × 3 tiap model.

    Raises:
        ValueError: Bila ``model`` tidak dikenal, ``min_inliers`` < 4, atau
            ``reprojection_error`` tidak positif.
    """
    if model not in {"similarity", "homography"}:
        raise ValueError("model must be similarity or homography")
    if min_inliers < 4 or reprojection_error <= 0:
        raise ValueError("min_inliers >= 4 and reprojection_error > 0 required")
    estimator = estimate_similarity if model == "similarity" else estimate_homography
    remaining = _orient_pairs(pairs, points_xy)
    accepted, shifts, matrices = [], [], []
    for _ in range(max_models):
        if len(remaining) < min_inliers:
            break
        # Arah sebaliknya ikut dicoba karena rotasi bisa membalik urutan spasial pasangan.
        directed = remaining + [(j, i) for i, j in remaining]
        source = np.float32([points_xy[i] for i, _ in directed])
        target = np.float32([points_xy[j] for _, j in directed])
        matrix, inliers = estimator(source, target, reprojection_error)
        if matrix is None or inliers is None or not np.isfinite(matrix).all():
            break
        projected = cv2.perspectiveTransform(source.reshape(-1, 1, 2), matrix).reshape(-1, 2)
        keep = inliers.ravel().astype(bool) & (
            np.linalg.norm(projected - target, axis=1) <= reprojection_error
        )
        selected_pairs = {tuple(sorted(directed[k])) for k in np.flatnonzero(keep)}
        # Hipotesis ini dibuang dari sisa pasangan walaupun nanti ditolak.
        remaining = [(i, j) for i, j in remaining if tuple(sorted((i, j))) not in selected_pairs]
        if len(selected_pairs) < min_inliers:
            break
        # Homografi di sini model planar, bukan bukti invariansi sudut pandang 3D.
        if not _has_plausible_area(source[keep], target[keep]):
            continue
        if all(_is_spread_out(points, min_inliers) for points in (source[keep], target[keep])):
            accepted.extend(sorted(selected_pairs))
            matrices.append(matrix)
            dy_dx = np.median(target[keep] - source[keep], axis=0)[::-1]
            shifts.append(np.rint(dy_dx).astype(np.int32))
    return (
        sorted(set(accepted)),
        np.asarray(shifts, dtype=np.int32).reshape(-1, 2),
        matrices,
    )


def verify_similarity_pairs(
    pairs: Iterable[tuple[int, int]],
    points_xy: np.ndarray,
    min_inliers: int = 6,
    reprojection_error: float = 3.0,
    max_models: int = 8,
) -> tuple[list[tuple[int, int]], np.ndarray]:
    """Antarmuka lama: ``verify_geometric_pairs`` dengan model similarity tanpa matriks.

    Args:
        pairs: Pasangan indeks titik ``(i, j)``.
        points_xy: Koordinat (x, y) semua titik.
        min_inliers: Jumlah inlier minimum per model.
        reprojection_error: Ambang galat reproyeksi dalam piksel.
        max_models: Jumlah putaran RANSAC maksimum.

    Returns:
        Tuple ``(accepted, shifts)`` seperti pada ``verify_geometric_pairs``.
    """
    accepted, shifts, _ = verify_geometric_pairs(
        pairs, points_xy, min_inliers, reprojection_error, max_models
    )
    return accepted, shifts
