"""Standardisasi vektor fitur per citra. Tidak dipakai di paper."""

import numpy as np
from numpy.typing import ArrayLike


def standardize_feature_vectors(features: ArrayLike) -> np.ndarray:
    """Ubah tiap dimensi fitur menjadi skor-z per citra, lalu bagi dengan √D.

    Dengan pembagian √D, jarak Euklides antarfitur menjadi RMS selisih skor-z. Tidak
    ada label atau data lintas citra yang dipakai. Dimensi konstan (simpangan baku
    <= 1e-6) dibagi 1 sehingga kontribusinya nol.

    Args:
        features: Matriks fitur berdimensi (N, D).

    Returns:
        Matriks fitur terstandardisasi ``float32`` berdimensi (N, D).
    """
    values = np.asarray(features, dtype=np.float32)
    mean = values.mean(axis=0)
    scale = values.std(axis=0)
    scale = np.where(scale > 1e-6, scale, 1.0)
    return ((values - mean) / scale / np.sqrt(values.shape[1])).astype(np.float32)
