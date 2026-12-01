"""Fungsi per citra yang dijalankan paralel oleh notebook (harus bisa diimpor oleh worker spawn)."""
from __future__ import annotations

import datetime as dt
import json
import multiprocessing as mp
import os
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Sequence

import cv2
import numpy as np

from experiments.paper.lib.bench_common import (BLOCK_FIXED, DATA_DIR, SRC_FEATURE, Condition,
                                                apply_attack, apply_prefilter, attack_seed,
                                                load_sample)
from src.blocks import extract_blocks
from src.detectors.block_features import extract_block_features
from src.detectors.copymove_block import detect_copymove_block
from src.detectors.copymove_sift import detect_copymove_sift
from src.metrics import calculate_pixel_metrics, calculate_psnr
from src.postprocess import build_detection_mask
from src.preprocessing import to_grayscale

TEST_FIELDS = ["set", "label", "kategori", "skenario", "kondisi", "tingkat", "metode",
               "TP", "FP", "FN", "precision", "recall", "F1", "terdeteksi", "waktu_ms", "PSNR"]


# ---------------------------------------------------------------- eksekusi paralel
def run_parallel(func: Callable, jobs: Sequence[dict], workers: int, label: str = "") -> List:
    """Jalankan func(**job) untuk semua job; hasil list digabung. Urutan hasil tidak dijamin."""
    out, t0, n = [], time.time(), len(jobs)
    step = max(1, n // 20)

    def collect(i, res):
        out.extend(res if isinstance(res, list) else [res])
        if (i + 1) % step == 0 or i + 1 == n:
            el = time.time() - t0
            eta = el / (i + 1) * (n - i - 1)
            print(f"[{label}] {i + 1}/{n} job | {el / 60:.1f} mnt berjalan | sisa ~{eta / 60:.1f} mnt",
                  flush=True)

    if workers <= 1:
        for i, job in enumerate(jobs):
            collect(i, func(**job))
        return out
    # OpenCV bisa macet di worker hasil fork; spawn memulai interpreter bersih.
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as pool:
        futs = [pool.submit(func, **job) for job in jobs]
        for i, f in enumerate(as_completed(futs)):
            collect(i, f.result())
    return out


def run_metadata(started: dt.datetime, finished: dt.datetime, workers: int, **extra) -> dict:
    cpu = platform.processor() or ""
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    return dict(mulai=started.isoformat(timespec="seconds"),
                selesai=finished.isoformat(timespec="seconds"),
                durasi_detik=round((finished - started).total_seconds(), 1),
                python=sys.version.split()[0], opencv=cv2.__version__, numpy=np.__version__,
                platform=platform.platform(), cpu=cpu, cpu_logical=os.cpu_count(),
                workers=workers, **extra)


def now() -> dt.datetime:
    return dt.datetime.now().astimezone()


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------- jalur cepat penyetelan blok
# Mereplikasi src.matching.lexsort + shift_voting tanpa loop Python: kandidat dihitung sekali
# dengan batas paling longgar (eps terbesar, d_min terkecil), lalu disaring per kombinasi.
# Kesetaraan dengan detect_copymove_block diuji oleh verify_fast_path.
def block_candidates(gray: np.ndarray, method: str, block_size: int, min_std: float,
                     window: int, eps_max: float, d_min_min: float) -> dict:
    cfg = dict(BLOCK_FIXED, feature=SRC_FEATURE[method], block_size=block_size)
    blocks, coords = extract_blocks(gray, block_size=block_size, stride=1, min_std=min_std)
    n = len(blocks)
    empty = dict(coords=coords, d2=np.empty(0, np.float32), sp2=np.empty(0, np.int64),
                 code=np.empty(0, np.int64), pairs=np.empty((0, 2), np.int64))
    if n < 2:
        return empty
    feats = extract_block_features(SRC_FEATURE[method], blocks, coords, gray, block_size, cfg)
    scaled = feats.astype(np.float32)
    order = np.lexsort(np.rint(scaled).astype(np.int32).T[::-1])
    k_max = min(max(int(window), 2), n)
    yx = coords.astype(np.int64)
    parts = []
    for k in range(1, k_max + 1):
        if k >= n:
            break
        i, j = order[:-k], order[k:]
        diff = scaled[i] - scaled[j]
        d2 = np.einsum("ij,ij->i", diff, diff)
        sy, sx = yx[i, 0] - yx[j, 0], yx[i, 1] - yx[j, 1]
        sp2 = sy * sy + sx * sx
        keep = (d2 <= np.float32(eps_max) ** 2) & (sp2 >= d_min_min ** 2)
        parts.append((i[keep], j[keep], d2[keep], sp2[keep], sy[keep], sx[keep]))
    if not parts:
        return empty
    i, j, d2, sp2, sy, sx = (np.concatenate(p) for p in zip(*parts))
    flip = (sy < 0) | ((sy == 0) & (sx < 0))
    sy, sx = np.where(flip, -sy, sy), np.where(flip, -sx, sx)
    return dict(coords=coords, d2=d2, sp2=sp2, code=(sy + 1024) * 4096 + (sx + 1024),
                pairs=np.stack([np.minimum(i, j), np.maximum(i, j)], 1))


def mask_from_candidates(cands: dict, shape, block_size: int, eps: float, d_min: float,
                         threshold_t: int, area_min: int) -> np.ndarray:
    keep = (cands["d2"] <= np.float32(eps) ** 2) & (cands["sp2"] >= d_min ** 2)
    codes = cands["code"][keep]
    if codes.size == 0:
        return np.zeros(shape, np.uint8)
    uniq, counts = np.unique(codes, return_counts=True)
    winners = uniq[counts >= threshold_t]
    if winners.size == 0:
        return np.zeros(shape, np.uint8)
    pairs = cands["pairs"][keep][np.isin(codes, winners)]
    return build_detection_mask(shape, pairs.tolist(), cands["coords"], block_size, area_min)


def tune_block_job(set_id: str, label: int, method: str, block_size: int, min_std: float,
                   grid: List[dict], area_min: int, stage: str,
                   data_dir: str = str(DATA_DIR)) -> List[dict]:
    """grid: daftar dict(eps, d_min, threshold_t). Satu ekstraksi fitur untuk semua kombinasi."""
    cv2.setNumThreads(1)
    s = load_sample(set_id, label, data_dir=Path(data_dir))
    gray = to_grayscale(s.image, method="intensity")
    t0 = time.perf_counter()
    cands = block_candidates(gray, method, block_size, min_std, block_size,
                             max(g["eps"] for g in grid), min(g["d_min"] for g in grid))
    t_feat = (time.perf_counter() - t0) * 1000
    rows = []
    for g in grid:
        mask = mask_from_candidates(cands, gray.shape, block_size, g["eps"], g["d_min"],
                                    g["threshold_t"], area_min)
        m = calculate_pixel_metrics(mask, s.gt_mask)
        rows.append(dict(tahap=stage, metode=method, set=set_id, label=label,
                         block_size=block_size, threshold_t=g["threshold_t"], d_min=g["d_min"],
                         eps=g["eps"], min_std=min_std, area_min=area_min,
                         TP=m["tp"], FP=m["fp"], FN=m["fn"], F1=m["f1"],
                         terdeteksi=int(bool(mask.any())), waktu_fitur_ms=round(t_feat, 1)))
    return rows


def verify_fast_path(set_id: str, label: int, method: str, cfg: dict,
                     data_dir: str = str(DATA_DIR)) -> dict:
    """Bandingkan mask jalur cepat dengan detect_copymove_block asli (harus identik)."""
    cv2.setNumThreads(1)
    s = load_sample(set_id, label, data_dir=Path(data_dir))
    full = dict(BLOCK_FIXED, feature=SRC_FEATURE[method], window=cfg["block_size"], **cfg)
    t0 = time.perf_counter()
    ref = detect_copymove_block(s.image, full).mask
    t_ref = time.perf_counter() - t0
    gray = to_grayscale(s.image, method="intensity")
    t0 = time.perf_counter()
    cands = block_candidates(gray, method, cfg["block_size"], cfg["min_std"], cfg["block_size"],
                             cfg["eps"], cfg["d_min"])
    fast = mask_from_candidates(cands, gray.shape, cfg["block_size"], cfg["eps"], cfg["d_min"],
                                cfg["threshold_t"], cfg["area_min"])
    t_fast = time.perf_counter() - t0
    diff = int(np.count_nonzero((ref > 0) != (fast > 0)))
    return dict(set=set_id, label=label, metode=method, piksel_berbeda=diff,
                piksel_mask_asli=int(np.count_nonzero(ref)), identik=diff == 0,
                detik_asli=round(t_ref, 2), detik_cepat=round(t_fast, 2))


# ---------------------------------------------------------------- SIFT
def tune_sift_job(set_id: str, label: int, grid: List[dict], d_min: float, area_min: int,
                  stage: str, data_dir: str = str(DATA_DIR)) -> List[dict]:
    from experiments.paper.lib.bench_common import SIFT_FIXED
    cv2.setNumThreads(1)
    s = load_sample(set_id, label, data_dir=Path(data_dir))
    rows = []
    for g in grid:
        cfg = dict(SIFT_FIXED, d_min=d_min, area_min=area_min, **g)
        res = detect_copymove_sift(s.image, cfg)
        m = calculate_pixel_metrics(res.mask, s.gt_mask)
        rows.append(dict(tahap=stage, metode="SIFT", set=set_id, label=label,
                         ratio_threshold=g["ratio_threshold"], min_inliers=g["min_inliers"],
                         d_min=d_min, area_min=area_min, TP=m["tp"], FP=m["fp"], FN=m["fn"],
                         F1=m["f1"], terdeteksi=int(res.is_forged),
                         waktu_ms=round(res.timings["total_ms"], 1)))
    return rows


# ---------------------------------------------------------------- pengujian (detektor src asli)
def run_detector(method: str, image: np.ndarray, cfg: dict):
    if method == "SIFT":
        return detect_copymove_sift(image, cfg)
    return detect_copymove_block(image, cfg)


def test_job(set_id: str, label: int, category: str, cond: Condition, cond_index: int,
             configs: Dict[str, dict], methods: Iterable[str], mask_dir: str = "",
             data_dir: str = str(DATA_DIR)) -> List[dict]:
    cv2.setNumThreads(1)
    s = load_sample(set_id, label, data_dir=Path(data_dir))
    attacked = apply_attack(cond, s.image, attack_seed(set_id, cond_index))
    psnr = calculate_psnr(s.image, attacked)
    image = apply_prefilter(attacked, cond.prefilter)
    rows = []
    for method in methods:
        res = run_detector(method, image, configs[method])
        m = calculate_pixel_metrics(res.mask, s.gt_mask)
        if mask_dir:
            cv2.imwrite(str(Path(mask_dir) / f"{s.sample_id}_{method}.png"), res.mask)
        rows.append(dict(set=set_id, label=label, kategori=category, skenario=cond.scenario,
                         kondisi=cond.name, tingkat=cond.level, metode=method,
                         TP=m["tp"], FP=m["fp"], FN=m["fn"], precision=round(m["precision"], 6),
                         recall=round(m["recall"], 6), F1=round(m["f1"], 6),
                         terdeteksi=int(res.is_forged),
                         waktu_ms=round(res.timings["total_ms"], 1),
                         PSNR="inf" if np.isinf(psnr) else round(float(psnr), 3)))
    return rows


def timing_job(set_id: str, label: int, method: str, cfg: dict,
               data_dir: str = str(DATA_DIR)) -> dict:
    cv2.setNumThreads(1)
    s = load_sample(set_id, label, data_dir=Path(data_dir))
    t0 = time.perf_counter()
    run_detector(method, s.image, cfg)
    return dict(set=set_id, metode=method, block_size=cfg.get("block_size"),
                min_std=cfg.get("min_std"), detik=time.perf_counter() - t0)
