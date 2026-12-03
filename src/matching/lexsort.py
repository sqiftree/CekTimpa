"""Pencarian pasangan kandidat lewat pengurutan leksikografis fitur."""

import numpy as np

Candidate = tuple[tuple[int, int], int, int]


def find_candidates(
    features: np.ndarray,
    coords: np.ndarray,
    k_neighbors: int,
    eps_val: float,
    d_min_sq: float,
) -> list[Candidate]:
    """Bandingkan tiap blok dengan K blok sesudahnya dalam urutan leksikografis fitur.

    Fitur dibulatkan ke bilangan bulat terdekat hanya untuk menentukan urutan; jarak
    tetap dihitung pada fitur aslinya. Pasangan diterima bila jarak fiturnya paling
    besar ε dan jarak spasialnya paling kecil d_min.

    Pencocokan leksikografis mengikuti Wandji dkk. (2013) dan Kaplan dkk. (2020). Paper
    memakai K = B mengikuti Tn = b Wandji dkk. (2013), dan d_min dari kandidat {2B, 50}
    (Wandji dkk., 2013; Christlein dkk., 2012).

    Args:
        features: Vektor fitur ``float32`` berdimensi (N, D).
        coords: Koordinat (y, x) blok berdimensi (N, 2).
        k_neighbors: Jumlah pembanding K setelah tiap blok dalam urutan.
        eps_val: Ambang jarak fitur ε.
        d_min_sq: Kuadrat jarak spasial minimum d_min².

    Returns:
        Daftar ``((i, j), dy, dx)`` dengan ``i < j`` dan (dy, dx) = koordinat blok
        pertama dalam urutan dikurangi koordinat blok kedua.
    """
    n_blocks = len(features)
    q_feats = np.rint(features).astype(np.int32)
    # np.lexsort memakai kunci terakhir sebagai kunci utama, jadi kolom dibalik agar
    # dimensi fitur pertama menjadi kunci utama.
    order = np.lexsort(q_feats.T[::-1])
    eps_sq = eps_val**2
    candidates = []
    for pos in range(n_blocks):
        i = int(order[pos])
        yi, xi = int(coords[i, 0]), int(coords[i, 1])
        end_pos = min(pos + 1 + k_neighbors, n_blocks)
        for next_pos in range(pos + 1, end_pos):
            j = int(order[next_pos])
            diff = features[i] - features[j]
            if float(np.dot(diff, diff)) > eps_sq:
                continue
            yj, xj = int(coords[j, 0]), int(coords[j, 1])
            if (yi - yj) ** 2 + (xi - xj) ** 2 < d_min_sq:
                continue
            candidates.append(((min(i, j), max(i, j)), yi - yj, xi - xj))
    return candidates
