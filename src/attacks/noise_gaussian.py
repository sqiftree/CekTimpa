"""Serangan derau Gaussian aditif."""

import numpy as np


def apply_gaussian_noise(
    image: np.ndarray,
    mean: float = 0.0,
    sigma: float = 10.0,
    seed: int | None = None,
) -> np.ndarray:
    """Tambahkan derau ``N(mean, sigma²)`` per piksel per kanal, lalu potong ke [0, 255].

    Rujukan: paper eq:attack_noise.
    """
    rng = np.random.RandomState(seed)
    noise = rng.normal(mean, sigma, image.shape)
    noisy_img = image.astype(np.float32) + noise
    return np.clip(noisy_img, 0, 255).astype(np.uint8)
