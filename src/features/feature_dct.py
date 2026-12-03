"""Fitur DCT: koefisien DCT-II frekuensi rendah dalam urutan zigzag."""

import numpy as np
from scipy.fft import dctn


def _zigzag_order(b: int) -> list[tuple[int, int]]:
    """Urutan (baris, kolom) zigzag JPEG untuk matriks b × b, dimulai dari DC."""
    order = []
    for diagonal in range(2 * b - 1):
        cells = [(y, diagonal - y) for y in range(b) if 0 <= diagonal - y < b]
        order.extend(cells[::-1] if diagonal % 2 == 0 else cells)
    return order


def extract_feature_dct(
    blocks: np.ndarray, n_coeffs: int = 16, include_dc: bool = False
) -> np.ndarray:
    """Ambil ``n_coeffs`` koefisien DCT-II ortonormal pertama dalam urutan zigzag.

    Koefisien DC dilewati secara bawaan supaya fitur tidak berubah oleh pergeseran
    kecerahan aditif (selama tidak terjadi clipping). Koefisien dibagi B supaya
    skalanya sebanding antarukuran blok. Paper memakai n = 16 supaya dimensinya sama
    dengan fitur A dan GS.

    Args:
        blocks: Blok keabuan persegi berdimensi (N, B, B).
        n_coeffs: Jumlah koefisien n.
        include_dc: Bila True, koefisien DC ikut diambil sebagai koefisien pertama.

    Returns:
        Vektor fitur ``float32`` berdimensi (N, n).

    Raises:
        ValueError: Bila blok tidak persegi atau ``n_coeffs`` melebihi jumlah koefisien.
    """
    if blocks.ndim != 3 or blocks.shape[1] != blocks.shape[2]:
        raise ValueError("blocks must have shape (N, B, B)")
    b = blocks.shape[1]
    if not 1 <= n_coeffs <= b * b - (not include_dc):
        raise ValueError("n_coeffs must be between 1 and B*B-1")
    start = 0 if include_dc else 1
    selected = _zigzag_order(b)[start : start + n_coeffs]
    coefficients = dctn(blocks.astype(np.float32), axes=(1, 2), norm="ortho")
    ys, xs = zip(*selected, strict=True)
    return (coefficients[:, ys, xs] / b).astype(np.float32)
