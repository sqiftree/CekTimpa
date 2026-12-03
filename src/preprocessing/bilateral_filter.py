"""Filter bilateral. Tidak dievaluasi di paper."""

import cv2
import numpy as np


def apply_bilateral_filter(
    image: np.ndarray,
    d: int = 3,
    sigma_color: float = 25.5,
    sigma_space: float = 1.0,
) -> np.ndarray:
    """Haluskan citra dengan filter bilateral (Kaplan dkk., 2020).

    Filter menimbang jarak spasial dan selisih intensitas, sehingga daerah homogen
    dihaluskan sementara tepi objek tetap tajam.

    Args:
        image: Citra ``uint8`` atau ``float32``.
        d: Diameter lingkungan piksel.
        sigma_color: Simpangan baku pada domain intensitas.
        sigma_space: Simpangan baku pada domain spasial.

    Returns:
        Citra hasil filter dengan tipe yang sama.
    """
    return cv2.bilateralFilter(
        image,
        d=int(d),
        sigmaColor=float(sigma_color),
        sigmaSpace=float(sigma_space),
    )
