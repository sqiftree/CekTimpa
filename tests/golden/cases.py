"""Kasus uji emas: menghitung keluaran ``src/`` untuk masukan tetap.

Modul ini dipakai dua kali: oleh ``make_golden.py`` sekali sebelum refactor untuk
menyimpan keluaran acuan, dan oleh ``tests/test_golden.py`` untuk membandingkan
keluaran kode sekarang dengan acuan tersebut secara bit demi bit.

Semua keluaran berupa ``dict[str, np.ndarray]``. Array besar yang tidak mudah
dimampatkan (overlay RGB, gambar visualisasi) disimpan sebagai sidik SHA-256 dari
dtype, shape, dan byte-nya, sehingga tetap setara dengan perbandingan bit demi bit.
"""

from __future__ import annotations

import hashlib
import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.paper.lib import attacks as paper_attacks  # noqa: E402
from experiments.paper.lib.bench_common import (  # noqa: E402
    DATA_DIR,
    RESULTS_DIR,
    SRC_FEATURE,
    load_sample,
    method_config,
)

GOLDEN_DIR = Path(__file__).resolve().parent / "data"
METHODS = ("A", "GS", "DCT", "SIFT")
# split.json["penyetelan"][::14]: 10 set penyetelan yang tersebar merata, tanpa set uji.
DATASET_SETS = ("001", "018", "036", "055", "079", "098", "118", "136", "162", "181")
N_FEATURE_ROWS = 100

Outputs = dict[str, np.ndarray]


# --------------------------------------------------------------------------- encoding
def digest(array: np.ndarray) -> np.ndarray:
    """Sidik SHA-256 dari dtype, shape, dan isi array."""
    array = np.ascontiguousarray(array)
    h = hashlib.sha256()
    h.update(array.dtype.str.encode())
    h.update(str(array.shape).encode())
    h.update(array.tobytes())
    return np.asarray(h.hexdigest())


def _json_default(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return {"__array__": value.tolist(), "dtype": value.dtype.str}
    if isinstance(value, tuple):
        return list(value)
    raise TypeError(f"tidak bisa dikodekan: {type(value)!r}")


def encode(value: Any) -> np.ndarray:
    """Ubah nilai Python/NumPy menjadi array yang bisa disimpan di .npz."""
    if isinstance(value, np.ndarray):
        return value
    if isinstance(value, dict):
        return np.asarray(json.dumps(value, sort_keys=True, default=_json_default))
    if value is None:
        return np.asarray("None")
    if isinstance(value, (list, tuple)):
        if len(value) and isinstance(value[0], np.ndarray):
            return np.asarray(json.dumps(list(value), default=_json_default))
        return np.asarray(value)
    return np.asarray(value)


def compact(out: Outputs, limit: int = 64 * 1024) -> Outputs:
    """Ganti array float besar dengan sidiknya ditambah 100 baris pertama."""
    result: Outputs = {}
    for key, value in out.items():
        if value.dtype.kind == "f" and value.nbytes > limit:
            result[key] = digest(value)
            result[f"{key}@head"] = value[:N_FEATURE_ROWS]
        else:
            result[key] = value
    return result


def pairs_array(pairs) -> np.ndarray:
    return np.asarray(list(pairs), dtype=np.int64).reshape(-1, 2)


def add(out: Outputs, prefix: str, values: dict[str, Any]) -> None:
    for key, value in values.items():
        out[f"{prefix}/{key}"] = encode(value)


def block_result_fields(res, full: bool = True) -> dict[str, Any]:
    fields = dict(
        mask=res.mask,
        boundary=res.boundary,
        overlay=res.overlay if full else digest(res.overlay),
        is_forged=res.is_forged,
        pairs=pairs_array(res.pairs),
        shifts=res.shifts,
        metadata=res.metadata,
        diagnostics=res.diagnostics,
        total_matches=res.total_matches,
        forged_pixels_count=res.forged_pixels_count,
        forged_area_percentage=res.forged_area_percentage,
        timing_keys=sorted(res.timings),
    )
    return fields


def sift_result_fields(res, full: bool = True) -> dict[str, Any]:
    keep = (lambda a: a) if full else digest
    return dict(
        mask=res.mask,
        boundary=res.boundary,
        overlay=keep(res.overlay),
        is_forged=res.is_forged,
        pairs=pairs_array(res.pairs),
        shifts=res.shifts,
        models=np.asarray(res.models, dtype=np.float64).reshape(-1, 3, 3),
        homography=res.homography,
        transform_type=res.transform_type,
        n_keypoints=res.n_keypoints,
        n_candidates=res.n_candidates,
        n_spatial=res.n_spatial,
        n_inliers=res.n_inliers,
        total_matches=res.total_matches,
        metadata=res.metadata,
        step1=digest(res.step1_keypoints_img),
        step2=digest(res.step2_candidates_img),
        step3=digest(res.step3_spatial_img),
        step4=digest(res.step4_ransac_img),
        timing_keys=sorted(res.timings),
    )


# --------------------------------------------------------------------------- inputs
def textured_rgb(height: int, width: int, seed: int) -> np.ndarray:
    """Citra RGB bertekstur halus dengan satu wilayah yang disalin (translasi murni)."""
    rs = np.random.RandomState(seed)
    noise = rs.randint(0, 256, (height, width, 3)).astype(np.uint8)
    image = cv2.GaussianBlur(noise, (0, 0), 1.5)
    image = cv2.normalize(image, None, 0, 255, cv2.NORM_MINMAX)
    size = max(24, min(height, width) // 4)
    image[height - size - 6 : height - 6, width - size - 4 : width - 4] = image[
        6 : 6 + size, 8 : 8 + size
    ]
    return image


def synthetic_images() -> dict[str, np.ndarray]:
    """Dua citra sintetis kecil dengan seed tetap, agar uji jalan tanpa dataset."""
    first = textured_rgb(160, 160, seed=2026)
    second = textured_rgb(128, 176, seed=7)
    second[:40, 100:] = 128  # daerah datar, untuk jalur penyaringan simpangan baku
    return {"syn1": first, "syn2": second}


def best_configs() -> dict[str, dict]:
    best = json.loads((RESULTS_DIR / "best_config.json").read_text())
    return {m: method_config(m, best) for m in METHODS}


def dataset_cases() -> dict[str, tuple]:
    """Nama berkas emas -> (set, label) untuk citra CoMoFoD."""
    return {
        f"comofod_{sid}_{'F' if label else 'O'}": (sid, label)
        for sid in DATASET_SETS
        for label in (1, 0)
    }


def dataset_available() -> bool:
    return (DATA_DIR / "images" / "forged" / f"{DATASET_SETS[0]}_F.png").exists()


# --------------------------------------------------------------------------- per citra
def method_outputs(
    image: np.ndarray, gt: np.ndarray, method: str, cfg: dict, full: bool
) -> Outputs:
    """Keluaran satu metode paper pada satu citra."""
    from src.blocks import extract_blocks
    from src.detectors.block_features import extract_block_features
    from src.detectors.copymove_block import detect_copymove_block
    from src.detectors.copymove_sift import detect_copymove_sift
    from src.matching.lexsort import find_candidates
    from src.metrics import calculate_pixel_metrics
    from src.preprocessing import to_grayscale

    out: Outputs = {}
    cv2.setRNGSeed(0)
    if method == "SIFT":
        res = detect_copymove_sift(image, cfg)
        add(out, method, sift_result_fields(res, full))
    else:
        res = detect_copymove_block(image, cfg)
        add(out, method, block_result_fields(res, full))
        block_size = int(cfg["block_size"])
        gray = to_grayscale(image, method="intensity")
        blocks, coords = extract_blocks(
            gray, block_size=block_size, stride=int(cfg["stride"]), min_std=float(cfg["min_std"])
        )
        features = extract_block_features(
            SRC_FEATURE[method], blocks, coords, gray, block_size, cfg
        )
        n = len(features)
        candidates = []
        if n >= 2:
            neighbors = min(max(int(cfg["window"]), 2), n)
            candidates = find_candidates(
                features.astype(np.float32),
                coords,
                neighbors,
                float(cfg["eps"]),
                float(cfg["d_min"]) ** 2,
            )
        flat = np.asarray(
            [(i, j, sy, sx) for (i, j), sy, sx in candidates], dtype=np.int64
        ).reshape(-1, 4)
        add(
            out,
            method,
            dict(
                n_blocks=n,
                coords=coords if full else digest(coords),
                features_first100=features[:N_FEATURE_ROWS],
                n_candidates=len(candidates),
                candidates=flat if full else digest(flat),
            ),
        )
    add(out, method, dict(pixel_metrics=calculate_pixel_metrics(res.mask, gt)))
    return out


def image_outputs(image: np.ndarray, gt: np.ndarray, full: bool) -> Outputs:
    out: Outputs = {"input/image_digest": digest(image), "input/gt_digest": digest(gt)}
    for method, cfg in best_configs().items():
        out.update(method_outputs(image, gt, method, cfg, full))
    return out


def comofod_outputs(set_id: str, label: int) -> Outputs:
    sample = load_sample(set_id, label)
    return image_outputs(sample.image, sample.gt_mask, full=False)


def synthetic_outputs() -> Outputs:
    out: Outputs = {}
    for name, image in synthetic_images().items():
        gt = np.zeros(image.shape[:2], np.uint8)
        for key, value in image_outputs(image, gt, full=True).items():
            out[f"{name}/{key}"] = value
        out[f"{name}/input/image"] = image
    return out


# --------------------------------------------------------------------------- serangan
def attack_outputs(module: Any = paper_attacks) -> Outputs:
    """Keluaran fungsi serangan dari ``experiments.paper.lib.attacks`` atau ``src.attacks``."""
    rgb = textured_rgb(64, 80, seed=3)
    gray = rgb[:, :, 1].copy()
    out: Outputs = {"input/rgb": rgb, "input/gray": gray}
    for name, image in (("rgb", rgb), ("gray", gray)):
        a = module
        cases = {
            "gaussian_noise_s10_seed5": a.apply_gaussian_noise(image, sigma=10, seed=5),
            "gaussian_noise_m3_s2_seed9": a.apply_gaussian_noise(image, mean=3, sigma=2, seed=9),
            "salt_pepper_0.02_seed5": a.apply_salt_pepper_noise(image, amount=0.02, seed=5),
            "salt_pepper_0.05_seed1": a.apply_salt_pepper_noise(image, amount=0.05, seed=1),
            "gaussian_blur_0.5": a.apply_gaussian_blur(image, sigma=0.5),
            "gaussian_blur_2": a.apply_gaussian_blur(image, sigma=2.0),
            "gamma_0.7": a.apply_gamma_correction(image, gamma=0.7),
            "gamma_1.6": a.apply_gamma_correction(image, gamma=1.6),
            "hist_eq": a.apply_histogram_equalization(image),
            "jpeg_90": a.apply_jpeg_compression(image, quality=90),
            "jpeg_30": a.apply_jpeg_compression(image, quality=30),
            "jpeg_0_clamped": a.apply_jpeg_compression(image, quality=0),
        }
        add(out, name, cases)
    return out


# --------------------------------------------------------------------------- metrik
def metric_outputs() -> Outputs:
    from src.metrics import calculate_image_metrics, calculate_pixel_metrics, calculate_psnr
    from src.metrics.pixel import prepare_ground_truth_mask

    rs = np.random.RandomState(4)
    pred = (rs.rand(48, 40) > 0.6).astype(np.uint8) * 255
    truth = (rs.rand(48, 40) > 0.5).astype(np.uint8) * 255
    jpeg_mask = rs.randint(0, 256, (16, 16)).astype(np.uint8)
    img_a = rs.randint(0, 256, (20, 24, 3)).astype(np.uint8)
    img_b = np.clip(img_a.astype(np.int16) + rs.randint(-5, 6, img_a.shape), 0, 255).astype(
        np.uint8
    )
    out: Outputs = {}
    add(
        out,
        "pixel",
        dict(
            random=calculate_pixel_metrics(pred, truth),
            empty_pred=calculate_pixel_metrics(np.zeros_like(truth), truth),
            empty_both=calculate_pixel_metrics(np.zeros_like(truth), np.zeros_like(truth)),
            perfect=calculate_pixel_metrics(truth, truth),
            bool_input=calculate_pixel_metrics(pred > 0, truth > 0),
        ),
    )
    labels_pred = np.array([1, 0, 1, 1, 0, 0, 1, 0])
    labels_true = np.array([1, 0, 0, 1, 1, 0, 1, 0])
    add(
        out,
        "image",
        dict(
            mixed=calculate_image_metrics(labels_pred, labels_true),
            one_class=calculate_image_metrics(np.array([1, 0, 1]), np.array([1, 1, 1])),
        ),
    )
    add(
        out,
        "psnr",
        dict(
            noisy=calculate_psnr(img_a, img_b),
            identical=calculate_psnr(img_a, img_a),
            normalized=calculate_psnr(img_a / 255.0, img_b / 255.0, data_range=1.0),
        ),
    )
    add(
        out,
        "gt_mask",
        dict(
            jpeg=prepare_ground_truth_mask(jpeg_mask, jpeg=True),
            lossless=prepare_ground_truth_mask(truth),
        ),
    )
    return out


# --------------------------------------------------------------------------- per fungsi
def unit_outputs() -> Outputs:
    """Keluaran semua fungsi publik src/ pada masukan sintetis kecil."""
    from src.blocks import extract_blocks
    from src.detectors import detect_copymove, get_detector
    from src.detectors.block_features import extract_block_features
    from src.detectors.copymove_block import detect_copymove_block
    from src.detectors.copymove_sift import detect_copymove_sift
    from src.detectors.keypoint_mask import _build_sift_mask
    from src.detectors.keypoint_visualization import _draw_self_matches
    from src.detectors.presets import image_adaptive_preset
    from src.detectors.transform_description import _classify_transform
    from src.features import (
        extract_feature_a,
        extract_feature_b,
        extract_feature_b_local,
        extract_feature_c,
        extract_feature_d,
        extract_feature_dct,
        extract_feature_dct_bilateral,
        extract_feature_h,
        get_dct_matrix,
        get_zigzag_indices,
        standardize_feature_vectors,
    )
    from src.forgery_generator import generate_synthetic_forgery
    from src.geometric import verify_geometric_pairs, verify_similarity_pairs
    from src.matching import match_features
    from src.matching.collinear import _filter_collinear_cluster
    from src.matching.kdtree import find_candidates as kdtree_candidates
    from src.matching.lexsort import find_candidates as lexsort_candidates
    from src.matching.shift_voting import select_winners, shift_key
    from src.postprocess import build_detection_mask, extract_boundary
    from src.preprocessing import (
        apply_bilateral_filter,
        apply_prefilter,
        compute_bilateral_multiscale_detail,
        rgb_to_hsi,
        to_grayscale,
    )
    from src.utils import create_overlay, draw_shift_lines

    out: Outputs = {}
    rgb = textured_rgb(96, 96, seed=11)
    gray = to_grayscale(rgb)

    # preprocessing
    hue, sat, inten = rgb_to_hsi(rgb)
    add(
        out,
        "pre",
        dict(
            gray_intensity=to_grayscale(rgb, "intensity"),
            gray_luminance=to_grayscale(rgb, "luminance"),
            gray_default=to_grayscale(rgb),
            gray_from_2d=to_grayscale(gray, "luminance"),
            gray_from_float=to_grayscale(rgb.astype(np.float32) * 1.3, "intensity"),
            lum_from_float=to_grayscale(rgb.astype(np.float32) * 1.3, "luminance"),
            hsi_h=hue,
            hsi_s=sat,
            hsi_i=inten,
            hsi_gray=np.stack(rgb_to_hsi(np.dstack([gray] * 3))),
            prefilter_none=apply_prefilter(gray),
            prefilter_median=apply_prefilter(gray, "median"),
            prefilter_median5=apply_prefilter(gray, "median", ksize=5),
            prefilter_gaussian=apply_prefilter(gray, "gaussian"),
            prefilter_gaussian2=apply_prefilter(gray, "gaussian", sigma=2.0),
            prefilter_rgb_gaussian=apply_prefilter(rgb, "gaussian"),
            prefilter_unknown=apply_prefilter(gray, "bogus"),
            bilateral=apply_bilateral_filter(gray),
            bilateral_custom=apply_bilateral_filter(gray, d=5, sigma_color=40.0, sigma_space=2.0),
            bilateral_detail=compute_bilateral_multiscale_detail(gray),
            bilateral_detail_custom=compute_bilateral_multiscale_detail(
                gray, d=5, sigma_space=1.5, sigma_color=30.0
            ),
        ),
    )

    # blocks
    for name, kwargs in {
        "b8_s1": dict(block_size=8, stride=1),
        "b16_s2": dict(block_size=16, stride=2),
        "b8_s3_std": dict(block_size=8, stride=3, min_std=20.0),
        "b8_s2_grad": dict(block_size=8, stride=2, min_grad_2d=3.0),
        "b8_s2_both": dict(block_size=8, stride=2, min_std=10.0, min_grad_2d=2.0),
        "default": dict(),
        "too_large": dict(block_size=128),
    }.items():
        blocks, coords = extract_blocks(gray, **kwargs)
        add(out, f"blocks/{name}", dict(blocks=blocks, coords=coords))
    flat = np.full((40, 40), 90, np.uint8)
    blocks, coords = extract_blocks(flat, block_size=8, stride=4, min_std=1.0)
    add(out, "blocks/flat_filtered", dict(blocks=blocks, coords=coords))

    # features
    blocks8, coords8 = extract_blocks(gray, block_size=8, stride=1)
    blocks16, coords16 = extract_blocks(gray, block_size=16, stride=3)
    detail = compute_bilateral_multiscale_detail(gray)
    detail8 = np.stack([detail[y : y + 8, x : x + 8] for y, x in coords8])
    add(
        out,
        "features",
        dict(
            a_g4=extract_feature_a(blocks8),
            a_g2=extract_feature_a(blocks8, g_sub=2),
            a_b16=extract_feature_a(blocks16),
            b_image=extract_feature_b(gray, coords8, block_size=8),
            b_image_b16=extract_feature_b(gray, coords16, block_size=16, sigma=0.7, g_samples=3),
            b_local=extract_feature_b_local(blocks8),
            b_local_custom=extract_feature_b_local(blocks16, sigma=1.7, g_samples=5),
            c=extract_feature_c(blocks8),
            c_norm=extract_feature_c(blocks16, low_freq_l=3, normalize=True),
            d=extract_feature_d(blocks8),
            d_bins=extract_feature_d(blocks16, radial_bins=5, normalize=True),
            h=extract_feature_h(blocks8),
            dct=extract_feature_dct(blocks8),
            dct_dc=extract_feature_dct(blocks8, n_coeffs=10, include_dc=True),
            dct_b16=extract_feature_dct(blocks16, n_coeffs=30),
            dct_bilateral=extract_feature_dct_bilateral(blocks8, detail8),
            dct_bilateral_p=extract_feature_dct_bilateral(blocks8, detail8, p_ratio=0.4),
            dct_matrix8=get_dct_matrix(),
            dct_matrix5=get_dct_matrix(5),
            zigzag8=get_zigzag_indices(),
            zigzag5=get_zigzag_indices(5),
            standardized=standardize_feature_vectors(extract_feature_a(blocks8)),
            standardized_const=standardize_feature_vectors(np.ones((5, 3)) * [1, 2, 3]),
        ),
    )
    selector_cfg = dict(g_sub=4, g_samples=4, n_coeffs=16, gaussian_sigma=1.0)
    for name, (ftype, extra) in {
        "A": ("A", {}),
        "B": ("B", {}),
        "B_image": ("B", dict(gaussian_context="image")),
        "C": ("C", dict(low_freq_l=3, fft_normalize=True)),
        "D": ("D", {}),
        "H": ("H", {}),
        "DCT": ("DCT", {}),
        "DCT_include_dc": ("DCT", dict(include_dc=True)),
        "DCT_BILATERAL": ("DCT_BILATERAL", dict(p_ratio=0.3)),
    }.items():
        cfg = dict(selector_cfg, **extra)
        out[f"selector/{name}"] = extract_block_features(ftype, blocks8, coords8, gray, 8, cfg)
    out["selector/A_no_image"] = extract_block_features(
        "A", blocks8, coords8, None, 8, selector_cfg
    )

    # matching
    feats = extract_feature_a(blocks8)
    for method, finder in (("kdtree", kdtree_candidates), ("lexsort", lexsort_candidates)):
        cands = finder(feats, coords8, 8, 3.0, 20.0**2)
        flat_c = np.asarray([(i, j, sy, sx) for (i, j), sy, sx in cands], np.int64).reshape(-1, 4)
        out[f"match/{method}_candidates"] = flat_c
        for tol in (1, 3):
            for collinear in (False, True):
                pairs, shifts = select_winners(cands, coords8, 5, tol, collinear)
                add(
                    out,
                    f"match/{method}_winners_tol{tol}_col{int(collinear)}",
                    dict(pairs=pairs_array(pairs), shifts=shifts),
                )
        for kwargs_name, kwargs in {
            "default": dict(),
            "paper": dict(q_step=1.0, eps=4.71, window=8, d_min=20.0, threshold_t=5),
            "q2_tol2": dict(q_step=2.0, eps=2.0, window=5, d_min=15.0, threshold_t=4, shift_tol=2),
            "collinear": dict(eps=3.0, d_min=10.0, threshold_t=3, reject_collinear=True),
        }.items():
            pairs, shifts = match_features(feats, coords8, method=method, **kwargs)
            add(
                out,
                f"match/{method}_match_{kwargs_name}",
                dict(pairs=pairs_array(pairs), shifts=shifts),
            )
    # pola periodik + derau: banyak vektor pergeseran berbeda untuk voting
    rs = np.random.RandomState(13)
    yy, xx = np.mgrid[:80, :80]
    periodic = (
        (
            120
            + 60 * np.sin(2 * np.pi * xx / 12)
            + 40 * np.cos(2 * np.pi * yy / 16)
            + rs.normal(0, 1.5, (80, 80))
        )
        .clip(0, 255)
        .astype(np.uint8)
    )
    pblocks, pcoords = extract_blocks(periodic, block_size=8, stride=2)
    pfeats = extract_feature_a(pblocks)
    for method, finder in (("kdtree", kdtree_candidates), ("lexsort", lexsort_candidates)):
        cands = finder(pfeats, pcoords, 6, 6.0, 12.0**2)
        flat_c = np.asarray([(i, j, sy, sx) for (i, j), sy, sx in cands], np.int64).reshape(-1, 4)
        out[f"match_periodic/{method}_candidates"] = flat_c
        for tol in (1, 2, 5):
            for collinear in (False, True):
                pairs, shifts = select_winners(cands, pcoords, 3, tol, collinear)
                add(
                    out,
                    f"match_periodic/{method}_winners_tol{tol}_col{int(collinear)}",
                    dict(pairs=pairs_array(pairs), shifts=shifts),
                )
        pairs, shifts = match_features(
            pfeats,
            pcoords,
            q_step=1.5,
            eps=4.0,
            window=6,
            d_min=12.0,
            threshold_t=3,
            method=method,
            shift_tol=2,
        )
        add(out, f"match_periodic/{method}_match", dict(pairs=pairs_array(pairs), shifts=shifts))
        mask = build_detection_mask(periodic.shape, pairs, pcoords, block_size=8, area_min=40)
        out[f"match_periodic/{method}_mask"] = mask

    pairs, shifts = match_features(feats[:1], coords8[:1])
    add(out, "match/single", dict(pairs=pairs_array(pairs), shifts=shifts))
    out["match/shift_keys"] = np.asarray(
        [
            shift_key(sy, sx, tol)
            for sy, sx in [(3, 4), (-3, 4), (0, -5), (0, 5), (-7, -2), (5, 5)]
            for tol in (1, 2, 4)
        ],
        np.int64,
    )
    line_coords = np.array([[0, i] for i in range(10)] + [[i, i] for i in range(10)])
    out["match/collinear"] = np.asarray(
        [
            _filter_collinear_cluster([(i, 0) for i in range(10)], line_coords),
            _filter_collinear_cluster([(i, 0) for i in range(10, 20)], line_coords, 0.5),
            _filter_collinear_cluster([(i, 0) for i in range(10, 20)], line_coords, 5.0),
            _filter_collinear_cluster([(0, 1), (1, 2)], line_coords),
        ]
    )

    # postprocess
    pairs, _ = match_features(
        feats, coords8, eps=3.0, window=8, d_min=20.0, threshold_t=5, method="lexsort"
    )
    mask = build_detection_mask(gray.shape, pairs, coords8, block_size=8, area_min=50)
    add(
        out,
        "post",
        dict(
            mask=mask,
            mask_area0=build_detection_mask(gray.shape, pairs, coords8, block_size=8, area_min=0),
            mask_default=build_detection_mask(gray.shape, pairs[:3], coords8),
            mask_empty=build_detection_mask(gray.shape, [], coords8),
            boundary=extract_boundary(mask),
            boundary_empty=extract_boundary(np.zeros_like(mask)),
        ),
    )

    # utils
    add(
        out,
        "utils",
        dict(
            overlay=create_overlay(rgb, mask, extract_boundary(mask)),
            overlay_alpha=create_overlay(rgb, mask, extract_boundary(mask), alpha=0.7),
            shift_lines=draw_shift_lines(rgb, pairs, coords8, block_size=8),
            shift_lines_few=draw_shift_lines(rgb, pairs, coords8, block_size=8, max_lines=3),
        ),
    )

    # geometric
    rs = np.random.RandomState(21)
    src_pts = rs.uniform(10, 90, (30, 2)).astype(np.float32)
    angle = np.deg2rad(12.0)
    rot = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    dst_pts = (src_pts @ rot.T * 1.1 + [120, 40]).astype(np.float32)
    outliers = rs.uniform(0, 200, (8, 2)).astype(np.float32)
    points = np.vstack([src_pts, dst_pts, outliers])
    geo_pairs = [(i, 30 + i) for i in range(30)] + [(60 + k, rs.randint(0, 60)) for k in range(8)]
    for model in ("similarity", "homography"):
        cv2.setRNGSeed(0)
        accepted, shifts, matrices = verify_geometric_pairs(geo_pairs, points, model=model)
        add(
            out,
            f"geo/{model}",
            dict(
                pairs=pairs_array(accepted),
                shifts=shifts,
                matrices=np.asarray(matrices, np.float64).reshape(-1, 3, 3),
            ),
        )
    cv2.setRNGSeed(0)
    accepted, shifts = verify_similarity_pairs(
        geo_pairs, points, min_inliers=5, reprojection_error=2.0, max_models=2
    )
    add(out, "geo/similarity_compat", dict(pairs=pairs_array(accepted), shifts=shifts))

    # transform description
    out["transform/descriptions"] = np.asarray(
        [
            _classify_transform(None),
            _classify_transform(np.array([[1, 0, 5.5], [0, 1, -3.25], [0, 0, 1]], float)),
            _classify_transform(np.array([[0.9, -0.3, 1], [0.3, 0.9, 2], [0, 0, 1]], float)),
            _classify_transform(np.array([[1, 0, 0], [0, 1, 0], [1e-3, 0, 1]], float)),
        ]
    )

    # detektor blok: semua jenis fitur dan opsi
    det_rgb = textured_rgb(112, 112, seed=5)
    base = dict(block_size=8, stride=2, d_min=20.0, threshold_t=4, eps=3.0, window=8, area_min=30)
    variants = {
        "A_kdtree": dict(feature="A"),
        "A_lexsort": dict(feature="A", match_method="lexsort"),
        "A_std_grad": dict(feature="A", min_std=5.0, min_grad_2d=1.0),
        "A_standardized": dict(feature="A", feature_scaling="standardized", eps=0.05),
        "A_prefilter_median": dict(feature="A", prefilter="median"),
        "A_prefilter_gaussian": dict(feature="A", prefilter="gaussian"),
        "A_collinear": dict(feature="A", reject_collinear=True, shift_tol=2),
        "B_block": dict(feature="B"),
        "B_image": dict(feature="b", gaussian_context="image"),
        "C": dict(feature="C", low_freq_l=3),
        "D": dict(feature="D"),
        "H": dict(feature="H", eps=2.0),
        "DCT": dict(feature="DCT", eps=1.0),
        "DCT_BILATERAL": dict(feature="DCT_BILATERAL", q_step=16.0, eps=5.0),
        "KP": dict(feature="KP", threshold_t=6, block_size=16),
        "q2": dict(feature="A", q_step=2.0),
        "too_few_blocks": dict(feature="A", block_size=8, min_std=200.0),
    }
    for name, extra in variants.items():
        cv2.setRNGSeed(0)
        res = detect_copymove_block(det_rgb, dict(base, **extra))
        add(out, f"detect_block/{name}", block_result_fields(res))
    cv2.setRNGSeed(0)
    add(out, "detect_block/defaults", block_result_fields(detect_copymove_block(det_rgb)))
    cv2.setRNGSeed(0)
    add(
        out,
        "detect_block/gray_input",
        block_result_fields(detect_copymove_block(det_rgb[:, :, 0].copy(), dict(base))),
    )

    # detektor SIFT
    sift_rgb = textured_rgb(160, 160, seed=2026)
    for name, cfg in {
        "default": None,
        "paper": dict(ratio_threshold=0.6, min_inliers=10, d_min=50, area_min=300),
        "homography": dict(geometry_model="homography", ratio_threshold=0.8, min_inliers=4),
        "loose": dict(ratio_threshold=0.9, min_inliers=4, kp_radius=4, area_min=0),
    }.items():
        cv2.setRNGSeed(0)
        add(out, f"detect_sift/{name}", sift_result_fields(detect_copymove_sift(sift_rgb, cfg)))
    cv2.setRNGSeed(0)
    add(
        out,
        "detect_sift/gray_input",
        sift_result_fields(detect_copymove_sift(sift_rgb[:, :, 1].copy())),
    )
    flat_rgb = np.full((64, 64, 3), 120, np.uint8)
    cv2.setRNGSeed(0)
    add(out, "detect_sift/flat", sift_result_fields(detect_copymove_sift(flat_rgb)))

    # registry
    for method, cfg in (
        ("sift", None),
        ("block", dict(base, feature="A")),
        ("bilateral", dict(base)),
        ("dct_bilateral", dict(base)),
    ):
        cv2.setRNGSeed(0)
        res = detect_copymove(det_rgb, method=method, config=cfg)
        fields = sift_result_fields(res) if method == "sift" else block_result_fields(res)
        add(out, f"registry/{method}", fields)
    cv2.setRNGSeed(0)
    res = get_detector(" Block ", default_config=dict(base, feature="DCT", eps=1.0)).detect(
        det_rgb, dict(threshold_t=5)
    )
    add(out, "registry/get_detector_block", block_result_fields(res))

    # keypoint helpers
    sift = cv2.SIFT_create(nfeatures=200)
    keypoints = sift.detect(cv2.cvtColor(sift_rgb, cv2.COLOR_RGB2GRAY), None)
    matches = [cv2.DMatch(i, len(keypoints) - 1 - i, 0) for i in range(min(40, len(keypoints)))]
    add(
        out,
        "keypoint",
        dict(
            sift_mask=_build_sift_mask(sift_rgb.shape, keypoints, matches),
            sift_mask_r5=_build_sift_mask(
                sift_rgb.shape, keypoints, matches[:5], kp_radius=5, area_min=0
            ),
            sift_mask_empty=_build_sift_mask(sift_rgb.shape, keypoints, []),
            draw=_draw_self_matches(sift_rgb, keypoints, matches),
            draw_step=_draw_self_matches(sift_rgb, keypoints, matches, max_lines=7),
            draw_empty=_draw_self_matches(sift_rgb, keypoints, []),
        ),
    )

    # preset adaptif
    presets = {}
    for name, image in {
        "small_rgb": det_rgb,
        "gray": det_rgb[:, :, 0].copy(),
        "flat": flat_rgb,
        "large": cv2.resize(det_rgb, (700, 1300)),
        "huge": cv2.resize(det_rgb, (1700, 1650)),
        "mid": cv2.resize(det_rgb, (300, 600)),
    }.items():
        for feature in ("A", "SIFT", "KP", "DCT"):
            presets[f"{name}_{feature}"] = image_adaptive_preset(image, feature)
    add(out, "presets", presets)

    # generator sintetis
    for mode in ("tampered", "Sampel 2", "clean_multi"):
        image, gt, meta = generate_synthetic_forgery(mode, (200, 240), seed=3)
        add(out, f"forgery/{mode}", dict(image=image, gt=gt, meta=meta))
    return compact(out)


UNIT_GROUPS: dict[str, Callable[[], Outputs]] = {
    "units": unit_outputs,
    "attacks": attack_outputs,
    "metrics": metric_outputs,
    "synthetic": synthetic_outputs,
}
