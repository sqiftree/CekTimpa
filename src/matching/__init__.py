"""Pencocokan fitur blok dan voting vektor pergeseran."""

import numpy as np

from .kdtree import find_candidates as find_kdtree_candidates
from .lexsort import find_candidates as find_lexsort_candidates
from .shift_voting import select_winners

__all__ = ["match_features"]


def match_features(
    features: np.ndarray,
    coords: np.ndarray,
    q_step: float = 1.0,
    eps: float = 2.0,
    window: int = 10,
    d_min: float = 30.0,
    threshold_t: int = 50,
    method: str = "kdtree",
    shift_tol: int = 1,
    reject_collinear: bool = False,
) -> tuple[list[tuple[int, int]], np.ndarray]:
    """Cari pasangan blok mirip, lalu pertahankan vektor pergeseran yang mendapat cukup suara.

    Fitur dibagi ``q_step`` sebelum dicari pasangannya, sehingga ``eps`` berlaku pada
    fitur yang sudah diskalakan.

    Args:
        features: Vektor fitur berdimensi (N, D).
        coords: Koordinat (y, x) blok berdimensi (N, 2).
        q_step: Faktor skala fitur Q; nilai di bawah 1e-4 dinaikkan ke 1e-4.
        eps: Ambang jarak Euklides fitur ε.
        window: Jumlah pembanding K per blok (minimal 2, maksimal N).
        d_min: Jarak spasial minimum antara dua blok pasangan.
        threshold_t: Ambang suara T untuk satu vektor pergeseran.
        method: ``"lexsort"`` (dipakai paper) atau ``"kdtree"``.
        shift_tol: Lebar bin vektor pergeseran dalam piksel.
        reject_collinear: Bila True, buang kelompok pasangan yang tersusun segaris.

    Returns:
        Tuple ``(pairs, shifts)``: daftar pasangan indeks blok ``(i, j)`` dengan
        ``i < j`` milik vektor pemenang, dan larik ``int32`` (M, 2) vektor pemenang
        (dy, dx) urut suara terbanyak.

    Raises:
        ValueError: Bila ``method`` tidak dikenal.
    """
    if method not in {"kdtree", "lexsort"}:
        raise ValueError("method must be kdtree or lexsort")
    n = len(features)
    if n < 2:
        return [], np.empty((0, 2), dtype=np.int32)
    q = max(float(q_step), 1e-4)
    scaled = features.astype(np.float32) / q
    neighbors = min(max(int(window), 2), n)
    backend = find_kdtree_candidates if method == "kdtree" else find_lexsort_candidates
    candidates = backend(scaled, coords, neighbors, float(eps), float(d_min) ** 2)
    return select_winners(candidates, coords, threshold_t, shift_tol, reject_collinear)
