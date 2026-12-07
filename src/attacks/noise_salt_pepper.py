"""Serangan derau salt-and-pepper."""

import numpy as np


def apply_salt_pepper_noise(
    image: np.ndarray,
    amount: float = 0.02,
    seed: int | None = None,
) -> np.ndarray:
    """Ubah sebagian piksel menjadi putih (255) atau hitam (0).

    Rujukan: paper sec:attack.
    """
    rng = np.random.RandomState(seed)
    noisy = image.copy()
    h, w = image.shape[:2]
    num_noisy = int(amount * h * w)

    coords_salt = [rng.randint(0, dim, num_noisy // 2) for dim in (h, w)]
    noisy[tuple(coords_salt)] = 255

    coords_pepper = [rng.randint(0, dim, num_noisy // 2) for dim in (h, w)]
    noisy[tuple(coords_pepper)] = 0

    return noisy
