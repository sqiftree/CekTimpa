"""Citra copy-move sintetis beserta mask ground truth, untuk demo aplikasi dan uji."""

from typing import Any

import numpy as np


def make_forgery(
    image: np.ndarray,
    patch_size: int = 64,
    shape: str = "rect",
    rotate_deg: float = 0.0,
    scale_factor: float = 1.0,
    seed: int | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Kerangka generator copy-move umum; belum diimplementasikan."""
    raise NotImplementedError("Generator pemalsuan belum diimplementasikan")


def generate_synthetic_forgery(
    mode: str = "tampered",
    image_size: tuple[int, int] = (256, 256),
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Buat citra sintetis berisi objek lingkaran bertekstur, dengan atau tanpa salinan."""
    h, w = image_size
    if min(h, w) < 192:
        raise ValueError("Synthetic demo requires image dimensions >= 192")
    rng = np.random.RandomState(seed)

    # Latar gradien halus + derau; tidak periodik agar tidak memicu false positive.
    y, x = np.ogrid[:h, :w]
    bg_r = np.clip(210 + 25 * (y / h) - 15 * (x / w), 0, 255)
    bg_g = np.clip(220 + 15 * (y / h) + 10 * (x / w), 0, 255)
    bg_b = np.clip(235 - 30 * (y / h) - 10 * (x / w), 0, 255)
    bg = np.stack([bg_r, bg_g, bg_b], axis=-1).astype(np.float32)

    noise = rng.normal(0, 1.5, (h, w, 3))
    image = np.clip(bg + noise, 0, 255).astype(np.uint8)

    gt_mask = np.zeros((h, w), dtype=np.uint8)

    # Objek 1: lingkaran bertekstur di (32, 32).
    obj_size = 48
    oy, ox = np.ogrid[:obj_size, :obj_size]
    cy, cx = obj_size / 2.0, obj_size / 2.0
    dist = np.sqrt((oy - cy) ** 2 + (ox - cx) ** 2)
    mask_circle = dist <= 22.0

    obj1 = np.zeros((obj_size, obj_size, 3), dtype=np.uint8)
    wave = (np.sin(dist * 0.4) * np.cos(ox * 0.3) * 60 + 128).astype(np.uint8)
    obj1[:, :, 0] = np.clip(wave * 0.2 + 20, 0, 255)
    obj1[:, :, 1] = np.clip(wave * 0.6 + 60, 0, 255)
    obj1[:, :, 2] = np.clip(wave * 1.0 + 120, 0, 255)
    obj1_noise = rng.randint(-12, 12, (obj_size, obj_size, 3)).astype(np.int16)
    obj1 = np.clip(obj1.astype(np.int16) + obj1_noise, 0, 255).astype(np.uint8)

    y1, x1 = 32, 32
    for c in range(3):
        patch = image[y1 : y1 + obj_size, x1 : x1 + obj_size, c]
        patch[mask_circle] = obj1[:, :, c][mask_circle]
        image[y1 : y1 + obj_size, x1 : x1 + obj_size, c] = patch

    mode_lower = mode.lower()
    is_tampered = "sampel 1" in mode_lower or "tampered" in mode_lower or "duplikasi" in mode_lower
    is_multi = "sampel 3" in mode_lower or "multi" in mode_lower

    metadata: dict[str, Any] = {
        "is_tampered": is_tampered,
        "object1_box": (x1, y1, obj_size, obj_size),
    }

    if is_tampered:
        # Salin objek 1 ke (144, 144).
        y2, x2 = 144, 144
        dy, dx = y2 - y1, x2 - x1

        for c in range(3):
            patch_target = image[y2 : y2 + obj_size, x2 : x2 + obj_size, c]
            patch_target[mask_circle] = obj1[:, :, c][mask_circle]
            image[y2 : y2 + obj_size, x2 : x2 + obj_size, c] = patch_target

        gt_mask[y1 : y1 + obj_size, x1 : x1 + obj_size][mask_circle] = 255
        gt_mask[y2 : y2 + obj_size, x2 : x2 + obj_size][mask_circle] = 255

        metadata.update(
            {
                "shift_vector": (dy, dx),
                "object2_box": (x2, y2, obj_size, obj_size),
                "description": (
                    f"🔴 Manipulasi Copy-Move: Objek lingkaran (32, 32) disalin ke ({y2}, {x2}) "
                    f"dengan pergeseran translasi Δ=({dy}, {dx})."
                ),
            }
        )

    elif is_multi:
        # Citra asli: objek 2 berbeda (segitiga) di (144, 144).
        y2, x2 = 144, 144
        mask_tri = (oy >= 6) & (ox >= (oy - 6) * 0.5) & (ox <= obj_size - (oy - 6) * 0.5)

        obj2 = np.zeros((obj_size, obj_size, 3), dtype=np.uint8)
        obj2[:, :, 0] = np.clip(225 - 2 * oy + 1 * ox, 0, 255)
        obj2[:, :, 1] = np.clip(110 + 1 * oy - 1 * ox, 0, 255)
        obj2[:, :, 2] = np.clip(35 + 1 * oy, 0, 255)
        obj2_noise = rng.randint(-10, 10, (obj_size, obj_size, 3)).astype(np.int16)
        obj2 = np.clip(obj2.astype(np.int16) + obj2_noise, 0, 255).astype(np.uint8)

        for c in range(3):
            patch_target = image[y2 : y2 + obj_size, x2 : x2 + obj_size, c]
            patch_target[mask_tri] = obj2[:, :, c][mask_tri]
            image[y2 : y2 + obj_size, x2 : x2 + obj_size, c] = patch_target

        metadata.update(
            {
                "shift_vector": None,
                "object2_box": (x2, y2, obj_size, obj_size),
                "description": (
                    "🟢 Citra Asli (Otentik Multi-Objek): Terdapat dua objek independen dengan "
                    "bentuk dan warna berbeda. Tidak ada pemalsuan salin-tempel."
                ),
            }
        )

    else:
        # Citra asli: hanya objek 1.
        metadata.update(
            {
                "shift_vector": None,
                "object2_box": None,
                "description": (
                    "🟢 Citra Asli (Otentik Objek Tunggal): Hanya memuat satu objek lingkaran "
                    "bertekstur pada (32, 32) tanpa manipulasi salin-tempel."
                ),
            }
        )

    return image, gt_mask, metadata
