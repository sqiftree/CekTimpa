"""Serangan derau Gaussian aditif."""

import numpy as np


def apply_gaussian_noise(
    image: np.ndarray,
    mean: float = 0.0,
    sigma: float = 10.0,
    seed: int | None = None,
) -> np.ndarray:
    """Tambahkan derau ``N(mean, sigma²)`` per piksel per kanal, lalu potong ke [0, 255].

    Derau dibangkitkan ``np.random.RandomState(seed)`` agar hasilnya sama dengan
    eksperimen paper untuk seed yang sama.

    Args:
        image: Citra ``uint8``.
        mean: Rerata derau.
        sigma: Simpangan baku derau.
        seed: Seed pembangkit acak; ``None`` berarti acak.

    Returns:
        Citra ``uint8`` berderau.
    """
    rng = np.random.RandomState(seed)
    noise = rng.normal(mean, sigma, image.shape)
    noisy_img = image.astype(np.float32) + noise
    return np.clip(noisy_img, 0, 255).astype(np.uint8)
