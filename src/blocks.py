"""Pembagian citra menjadi blok bertumpuk dan penyaringan blok datar."""

import numpy as np


def _empty_blocks(block_size: int, dtype: np.dtype) -> tuple[np.ndarray, np.ndarray]:
    return (
        np.empty((0, block_size, block_size), dtype=dtype),
        np.empty((0, 2), dtype=np.int32),
    )


def _block_coords(height: int, width: int, block_size: int, stride: int) -> np.ndarray:
    """Koordinat (y, x) pojok kiri atas semua blok, urut baris lalu kolom."""
    y_indices = np.arange(0, height - block_size + 1, stride, dtype=np.int32)
    x_indices = np.arange(0, width - block_size + 1, stride, dtype=np.int32)
    grid_y, grid_x = np.meshgrid(y_indices, x_indices, indexing="ij")
    return np.stack([grid_y.ravel(), grid_x.ravel()], axis=1)


def _min_gradient_2d(blocks: np.ndarray) -> np.ndarray:
    """Akar nilai eigen terkecil tensor struktur gradien tiap blok."""
    blocks_f = blocks.astype(np.float32)
    gy = np.diff(blocks_f, axis=1)[:, :, :-1]
    gx = np.diff(blocks_f, axis=2)[:, :-1, :]

    j_yy = np.mean(gy * gy, axis=(1, 2))
    j_xx = np.mean(gx * gx, axis=(1, 2))
    j_yx = np.mean(gy * gx, axis=(1, 2))

    trace = j_yy + j_xx
    disc = np.sqrt(np.maximum(0.0, (j_yy - j_xx) ** 2 + 4.0 * (j_yx**2)))
    lambda2 = 0.5 * (trace - disc)
    return np.sqrt(np.maximum(0.0, lambda2))


def extract_blocks(
    image_channel: np.ndarray,
    block_size: int = 16,
    stride: int = 2,
    min_std: float = 0.0,
    min_grad_2d: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Ambil semua blok B × B bertumpuk, lalu buang blok datar (σ_X < τ_σ).

    Rujukan: paper eq:num_blocks, eq:block_std; Christlein dkk. (2012).
    """
    if block_size < 1 or stride < 1:
        raise ValueError("block_size and stride must be positive")
    h, w = image_channel.shape[:2]
    if h < block_size or w < block_size:
        return _empty_blocks(block_size, image_channel.dtype)

    coords = _block_coords(h, w, block_size, stride)
    blocks = np.empty((len(coords), block_size, block_size), dtype=image_channel.dtype)
    for i, (y, x) in enumerate(coords):
        blocks[i] = image_channel[y : y + block_size, x : x + block_size]

    valid = np.ones(len(coords), dtype=bool)
    if min_std > 0.0:
        valid &= np.std(blocks, axis=(1, 2)) >= min_std
    if min_grad_2d > 0.0 and np.any(valid):
        valid &= _min_gradient_2d(blocks) >= min_grad_2d

    if not np.all(valid):
        blocks = blocks[valid]
        coords = coords[valid]
    return blocks, coords
