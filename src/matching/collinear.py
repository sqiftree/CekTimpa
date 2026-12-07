"""Filter bentuk spasial untuk kelompok pasangan blok. Tidak dipakai di paper."""

import numpy as np


def _filter_collinear_cluster(
    pair_indices: list[tuple[int, int]],
    coords: np.ndarray,
    min_minor_axis: float = 2.5,
) -> bool:
    """Periksa apakah blok pertama tiap pasangan menyebar dua dimensi, bukan segaris."""
    if len(pair_indices) < 4:
        return False

    pts = np.array([coords[i] for i, _ in pair_indices], dtype=np.float32)
    centered = pts - pts.mean(axis=0, keepdims=True)
    cov = np.cov(centered.T)
    eigvals = np.linalg.eigvalsh(cov)
    minor_std = float(np.sqrt(max(eigvals[0], 0.0)))
    return minor_std >= min_minor_axis
