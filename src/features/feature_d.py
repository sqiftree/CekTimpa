"""Fitur D: rerata magnitudo DFT per cincin radial. Tidak dievaluasi di paper."""

import numpy as np


def extract_feature_d(
    blocks: np.ndarray, radial_bins: int | None = None, normalize: bool = False
) -> np.ndarray:
    """Rerata magnitudo DFT 2D (setelah ``fftshift``) pada cincin jari-jari 1 sampai R.

    Args:
        blocks: Blok keabuan berdimensi (N, B, B).
        radial_bins: Jumlah cincin R; ``None`` berarti B // 2.
        normalize: Bila True, fitur dibagi B².

    Returns:
        Vektor fitur ``float32`` berdimensi (N, R).

    Raises:
        ValueError: Bila ``radial_bins`` di luar [1, B // 2].
    """
    n, b, _ = blocks.shape
    fft_shifted = np.fft.fftshift(np.fft.fft2(blocks.astype(np.float32)), axes=(1, 2))
    mag = np.abs(fft_shifted)

    center = b // 2
    y, x = np.ogrid[:b, :b]
    r_map = np.sqrt((x - center) ** 2 + (y - center) ** 2).astype(np.int32)

    max_r = b // 2 if radial_bins is None else int(radial_bins)
    if not 1 <= max_r <= b // 2:
        raise ValueError("radial_bins must be between 1 and B//2")
    features = np.zeros((n, max_r), dtype=np.float32)
    for r in range(1, max_r + 1):
        ring = r_map == r
        if np.any(ring):
            features[:, r - 1] = mag[:, ring].mean(axis=1)

    if normalize:
        features /= b**2
    return features
