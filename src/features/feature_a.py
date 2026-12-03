"""Fitur A: rerata intensitas sub-blok."""

import numpy as np


def extract_feature_a(blocks: np.ndarray, g_sub: int = 4) -> np.ndarray:
    """Fitur A: rerata intensitas tiap sub-blok pada grid J × J.

    Rujukan: paper eq:subblock_avg; Lin dkk. (2009).
    """
    n, b, _ = blocks.shape
    if g_sub < 1 or b % g_sub:
        raise ValueError("g_sub must divide block width")
    sub_size = b // g_sub
    reshaped = blocks.reshape(n, g_sub, sub_size, g_sub, sub_size)
    sub_means = reshaped.mean(axis=(2, 4), dtype=np.float32)
    return sub_means.reshape(n, g_sub * g_sub)
