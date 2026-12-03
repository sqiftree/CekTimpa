"""Fitur hibrida DCT-Bilateral (Kaplan dkk., 2020). Tidak dievaluasi di paper."""

import numpy as np


def get_dct_matrix(b: int = 8) -> np.ndarray:
    """Bangun matriks DCT-II 1D ortonormal C berukuran b × b.

    DCT 2D sebuah blok X adalah ``C @ X @ C.T``, sesuai Persamaan (1) dan (2)
    Kaplan dkk. (2020).

    Args:
        b: Ukuran matriks.

    Returns:
        Matriks ``float32`` berdimensi (b, b).
    """
    c = np.zeros((b, b), dtype=np.float32)
    for u in range(b):
        alpha = 1.0 / np.sqrt(b) if u == 0 else np.sqrt(2.0 / b)
        for x in range(b):
            c[u, x] = alpha * np.cos(np.pi * u * (2 * x + 1) / (2.0 * b))
    return c


def get_zigzag_indices(b: int = 8) -> np.ndarray:
    """Urutan indeks (baris, kolom) zigzag untuk matriks b × b, dimulai dari (0, 0).

    Args:
        b: Ukuran matriks.

    Returns:
        Larik ``int32`` berdimensi (b², 2).
    """
    rows, cols = b, b
    order = []
    for s in range(rows + cols - 1):
        if s % 2 == 0:
            r = min(s, rows - 1)
            c = s - r
            while r >= 0 and c < cols:
                order.append((r, c))
                r -= 1
                c += 1
        else:
            c = min(s, cols - 1)
            r = s - c
            while c >= 0 and r < rows:
                order.append((r, c))
                c -= 1
                r += 1
    return np.array(order, dtype=np.int32)


def extract_feature_dct_bilateral(
    blocks: np.ndarray,
    detail_blocks: np.ndarray,
    p_ratio: float = 0.25,
) -> np.ndarray:
    """Kalikan koefisien DCT blok dengan lapisan detail bilateral, lalu ambil P·B² koefisien zigzag.

    Langkahnya mengikuti Kaplan dkk. (2020): DCT-II 2D tiap blok (Persamaan 1),
    perkalian elemen dengan blok detail bilateral (langkah 5), pemindaian zigzag
    (langkah 6), dan pengambilan ``max(1, int(P·B²))`` koefisien pertama.

    Args:
        blocks: Blok keabuan berdimensi (N, B, B).
        detail_blocks: Blok lapisan detail bilateral D² dengan shape yang sama.
        p_ratio: Rasio koefisien P; 0,25 mengikuti Kaplan dkk. (2020).

    Returns:
        Vektor fitur ``float32`` berdimensi (N, max(1, int(P·B²))).

    Raises:
        ValueError: Bila shape blok tidak sama, blok tidak persegi, atau ``p_ratio``
            di luar (0, 1].
    """
    if blocks.ndim != 3 or blocks.shape != detail_blocks.shape:
        raise ValueError("blocks and detail_blocks must have equal (N, B, B) shapes")
    if blocks.shape[1] != blocks.shape[2] or not 0 < p_ratio <= 1:
        raise ValueError("square blocks and 0 < p_ratio <= 1 required")
    _, b, _ = blocks.shape
    c_dct = get_dct_matrix(b)

    dct_blocks = c_dct @ blocks.astype(np.float32) @ c_dct.T
    dct_bilateral = dct_blocks * detail_blocks.astype(np.float32)

    n_coef = max(1, int(p_ratio * b * b))
    zigzag_order = get_zigzag_indices(b)
    rows_idx = zigzag_order[:n_coef, 0]
    cols_idx = zigzag_order[:n_coef, 1]
    return dct_bilateral[:, rows_idx, cols_idx].astype(np.float32)
