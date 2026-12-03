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
    """Akar nilai eigen terkecil tensor struktur gradien tiap blok.

    Nilainya kecil bila blok datar atau hanya berisi tepi satu arah (garis lurus),
    dan besar bila blok bertekstur ke dua arah.
    """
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
    """Ambil semua blok B × B bertumpuk dengan langkah ``stride``, lalu saring blok datar.

    Blok dengan simpangan baku populasi di bawah ``min_std`` dibuang. Filter
    ``min_grad_2d`` (tensor struktur) tidak dipakai di paper.

    Paper memakai s = 1 mengikuti Christlein dkk. (2012) dan Wandji dkk. (2013), B dari
    kandidat {8, 16} (Kaplan dkk., 2020; Christlein dkk., 2012), dan τ_σ dari persentil
    10 σ_X blok data penyetelan. Gagasan membuang blok datar mengikuti Christlein dkk.
    (2012).

    Args:
        image_channel: Citra keabuan berdimensi (H, W).
        block_size: Sisi blok B.
        stride: Langkah geser s antarblok.
        min_std: Ambang simpangan baku τ_σ; 0 berarti filter mati.
        min_grad_2d: Ambang akar nilai eigen terkecil tensor struktur; 0 berarti
            filter mati.

    Returns:
        Tuple ``(blocks, coords)``: ``blocks`` berdimensi (N, B, B) dengan tipe
        ``image_channel``, dan ``coords`` ``int32`` berdimensi (N, 2) berisi (y, x) pojok
        kiri atas tiap blok, urut baris lalu kolom.

    Raises:
        ValueError: Bila ``block_size`` atau ``stride`` kurang dari 1.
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
