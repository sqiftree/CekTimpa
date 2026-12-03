"""Fitur A: rerata intensitas sub-blok."""

import numpy as np


def extract_feature_a(blocks: np.ndarray, g_sub: int = 4) -> np.ndarray:
    """Bagi tiap blok menjadi grid J × J sub-blok, lalu ambil rerata intensitas tiap sub-blok.

    Paper memakai J = 4 supaya A, GS, dan DCT sama-sama berdimensi 16 dan satu skala ε
    bisa dibandingkan.

    Args:
        blocks: Blok keabuan berdimensi (N, B, B).
        g_sub: Jumlah sub-blok per sisi J; harus membagi B.

    Returns:
        Vektor fitur ``float32`` berdimensi (N, J²), urut baris lalu kolom sub-blok.

    Raises:
        ValueError: Bila ``g_sub`` kurang dari 1 atau tidak membagi B.
    """
    n, b, _ = blocks.shape
    if g_sub < 1 or b % g_sub:
        raise ValueError("g_sub must divide block width")
    sub_size = b // g_sub
    reshaped = blocks.reshape(n, g_sub, sub_size, g_sub, sub_size)
    sub_means = reshaped.mean(axis=(2, 4), dtype=np.float32)
    return sub_means.reshape(n, g_sub * g_sub)
