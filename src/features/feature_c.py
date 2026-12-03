"""Fitur C: magnitudo DFT 2D frekuensi rendah. Tidak dievaluasi di paper."""

import numpy as np


def extract_feature_c(
    blocks: np.ndarray, low_freq_l: int = 4, normalize: bool = False
) -> np.ndarray:
    """Ambil magnitudo ``|F(u, v)|`` untuk 0 <= u, v < L dari DFT 2D tiap blok.

    Args:
        blocks: Blok keabuan berdimensi (N, B, B).
        low_freq_l: Jumlah frekuensi per sumbu L.
        normalize: Bila True, magnitudo dibagi B².

    Returns:
        Vektor fitur ``float32`` berdimensi (N, L²).

    Raises:
        ValueError: Bila ``low_freq_l`` di luar [1, B].
    """
    if not 1 <= low_freq_l <= blocks.shape[1]:
        raise ValueError("low_freq_l must be between 1 and block width")
    fft_blocks = np.fft.fft2(blocks.astype(np.float32))
    mag = np.abs(fft_blocks[:, :low_freq_l, :low_freq_l])
    if normalize:
        mag /= blocks.shape[1] ** 2
    return mag.reshape(len(blocks), -1).astype(np.float32)
