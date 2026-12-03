"""Nilai awal parameter adaptif per citra untuk aplikasi. Tidak dipakai di paper."""

import numpy as np


def _block_layout(short_side: int) -> tuple[int, int]:
    if short_side < 256:
        return 8, 1
    if short_side < 640:
        return 12, 2
    if short_side < 1600:
        return 16, 2
    return 24, 3


def _vote_threshold(short_side: int, texture: float) -> int:
    threshold_t = 6 if short_side < 512 else (8 if short_side < 1200 else 12)
    if texture > 10:
        threshold_t += 2
    elif texture < 1.5:
        threshold_t = max(4, threshold_t - 2)
    return threshold_t


def image_adaptive_preset(image: np.ndarray, feature: str) -> dict:
    """Perkirakan parameter awal dari ukuran, kontras, dan tekstur citra.

    Tekstur adalah median besar gradien pada citra yang diperkecil sampai sisi
    terpanjang sekitar 512 piksel. Nilai ini heuristik, bukan hasil kalibrasi.

    Args:
        image: Citra RGB (H, W, 3) atau keabuan (H, W) bertipe ``uint8``.
        feature: Nama metode di aplikasi (``"SIFT"``, ``"KP"``, ``"A"``, ...).

    Returns:
        Kamus parameter awal, ditambah ``texture`` dan ``short_side`` untuk ditampilkan.

    Raises:
        ValueError: Bila citra kosong, bukan ``uint8``, atau bukan keabuan/RGB.
    """
    if image is None or image.size == 0 or image.dtype != np.uint8:
        raise ValueError("image must be a nonempty uint8 array")
    if image.ndim == 2:
        gray = image
    elif image.ndim == 3 and image.shape[2] == 3:
        gray = np.dot(image[..., :3], [0.299, 0.587, 0.114]).astype(np.uint8)
    else:
        raise ValueError("image must be grayscale or RGB")

    height, width = gray.shape
    short_side = min(height, width)
    sample_step = max(1, int(np.ceil(max(height, width) / 512)))
    sample = gray[::sample_step, ::sample_step].astype(np.float32)
    if min(sample.shape) > 1:
        grad_y, grad_x = np.gradient(sample)
        texture = float(np.median(np.hypot(grad_x, grad_y)))
    else:
        texture = 0.0
    contrast = float(np.std(sample))

    block_size, stride = _block_layout(short_side)
    result = {
        "block_size": block_size,
        "stride": stride,
        "d_min": int(np.clip(round(short_side * 0.06), 10, 100)),
        "threshold_t": _vote_threshold(short_side, texture),
        "min_std": float(np.clip(round(contrast * 0.08), 2, 15)),
        "min_grad_2d": float(np.clip(round(texture * 0.4 * 2) / 2, 0.5, 6)),
        "area_min": int(np.clip(round(height * width * 0.00005 / 20) * 20, 20, 2000)),
        "n_features": int(np.clip(round(height * width / (640 * 480) * 3000), 1000, 12000)),
        "contrast_threshold": float(0.01 if texture < 1.5 else (0.02 if texture > 10 else 0.015)),
        "ransac_error": float(np.clip(round(short_side * 0.003 * 2) / 2, 2, 6)),
        "texture": texture,
        "short_side": short_side,
    }

    if feature == "SIFT":
        result["ratio_threshold"] = 0.75
    elif feature == "KP":
        result.update(ratio_threshold=0.78, block_size=16)
    return result
