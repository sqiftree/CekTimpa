"""Pencarian pasangan kandidat dengan KD-tree. Tidak dipakai di paper."""

import numpy as np
from scipy.spatial import cKDTree

Candidate = tuple[tuple[int, int], int, int]


def find_candidates(
    features: np.ndarray,
    coords: np.ndarray,
    k_neighbors: int,
    eps_val: float,
    d_min_sq: float,
) -> list[Candidate]:
    """Cari hingga K tetangga fitur terdekat tiap blok dalam radius ε dan jarak spasial >= d_min.

    Bila tetangga yang lolos batas spasial kurang dari K, jumlah tetangga yang dicari
    digandakan sampai cukup atau seluruh blok sudah diperiksa. Pasangan yang sama
    hanya dicatat sekali.

    Args:
        features: Vektor fitur berdimensi (N, D).
        coords: Koordinat (y, x) blok berdimensi (N, 2).
        k_neighbors: Jumlah tetangga K per blok.
        eps_val: Ambang jarak fitur ε.
        d_min_sq: Kuadrat jarak spasial minimum d_min².

    Returns:
        Daftar ``((i, j), dy, dx)`` dengan ``i < j`` dan (dy, dx) = koordinat blok
        kueri dikurangi koordinat tetangganya.
    """
    n_blocks = len(features)
    tree = cKDTree(features)
    seen_pairs = set()
    candidates = []
    for i in range(n_blocks):
        yi, xi = map(int, coords[i])
        k = min(k_neighbors + 1, n_blocks)
        while True:
            distances, indices = tree.query(features[i], k=k, distance_upper_bound=eps_val)
            eligible = []
            for distance, j in zip(np.atleast_1d(distances), np.atleast_1d(indices), strict=True):
                j = int(j)
                if j == i or j >= n_blocks or not np.isfinite(distance):
                    continue
                yj, xj = map(int, coords[j])
                if (yi - yj) ** 2 + (xi - xj) ** 2 >= d_min_sq:
                    eligible.append(j)
            if len(eligible) >= k_neighbors or k == n_blocks or not np.all(np.isfinite(distances)):
                break
            k = min(2 * k, n_blocks)
        for j in eligible[:k_neighbors]:
            pair = (min(i, j), max(i, j))
            if pair in seen_pairs:
                continue
            seen_pairs.add(pair)
            yj, xj = map(int, coords[j])
            candidates.append((pair, yi - yj, xi - xj))
    return candidates
