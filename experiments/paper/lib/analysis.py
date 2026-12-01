"""Analisis awal data penyetelan (EXPERIMENT.md §5.3) dan E6 sensitivitas fitur."""
from __future__ import annotations

from typing import Dict, List, Sequence

import cv2
import numpy as np

from experiments.paper.lib.attacks import apply_gaussian_noise
from experiments.paper.lib.bench_common import BLOCK_FIXED, SRC_FEATURE, load_gt, load_sample
from src.detectors.block_features import extract_block_features
from src.preprocessing import to_grayscale

ARTIFACT_PX = 10  # komponen mask lebih kecil dari ini dianggap artefak anotasi
STD_BINS = np.arange(0, 128.0001, 0.01)


def block_std_map(gray: np.ndarray, b: int) -> np.ndarray:
    """Simpangan baku populasi tiap blok b x b (stride 1), sama dengan np.std di src.blocks."""
    g = gray.astype(np.float64)
    s1, s2 = cv2.integral(g), cv2.integral(g * g)

    def box(s):
        return s[b:, b:] - s[:-b, b:] - s[b:, :-b] + s[:-b, :-b]

    n = b * b
    mean = box(s1) / n
    return np.sqrt(np.maximum(box(s2) / n - mean * mean, 0.0))


def std_histogram(set_ids: Sequence[str], b: int) -> np.ndarray:
    hist = np.zeros(len(STD_BINS) - 1, np.int64)
    for sid in set_ids:
        for label in (1, 0):
            gray = to_grayscale(load_sample(sid, label).image, method="intensity")
            hist += np.histogram(np.clip(block_std_map(gray, b), 0, 127.999), STD_BINS)[0]
    return hist


def hist_percentile(hist: np.ndarray, q: float) -> float:
    cdf = np.cumsum(hist) / hist.sum()
    return float(STD_BINS[np.searchsorted(cdf, q / 100.0) + 1])


def sample_block_positions(set_ids: Sequence[str], labels: Sequence[int], b: int, min_std: float,
                           n: int, rng: np.random.Generator) -> List[tuple]:
    """n posisi blok acak (set, label, y, x) yang lolos ambang simpangan baku."""
    per_image = int(np.ceil(n / (len(set_ids) * len(labels)))) + 1
    out = []
    for sid in set_ids:
        for label in labels:
            gray = to_grayscale(load_sample(sid, label).image, method="intensity")
            ys, xs = np.nonzero(block_std_map(gray, b) >= min_std)
            if len(ys) == 0:
                continue
            pick = rng.choice(len(ys), size=min(per_image, len(ys)), replace=False)
            out += [(sid, label, int(ys[k]), int(xs[k])) for k in pick]
    idx = rng.choice(len(out), size=min(n, len(out)), replace=False)
    return [out[k] for k in idx]


def _rgb_patches(positions: List[tuple], b: int) -> np.ndarray:
    cache, out = {}, []
    for sid, label, y, x in positions:
        if (sid, label) not in cache:
            cache[(sid, label)] = load_sample(sid, label).image
        out.append(cache[(sid, label)][y:y + b, x:x + b])
    return np.stack(out)


def features(method: str, gray_blocks: np.ndarray, b: int) -> np.ndarray:
    cfg = dict(BLOCK_FIXED, feature=SRC_FEATURE[method], block_size=b)
    coords = np.zeros((len(gray_blocks), 2), np.int32)
    return extract_block_features(SRC_FEATURE[method], gray_blocks, coords, None, b, cfg)


def _noisy_gray(patches: np.ndarray, sigma: float, seed: int) -> np.ndarray:
    """Derau Gaussian per kanal RGB (seperti serangan E3) lalu keabuan intensitas src/."""
    noisy = apply_gaussian_noise(patches.reshape(-1, patches.shape[2], 3), sigma=sigma, seed=seed)
    return to_grayscale(noisy, method="intensity").reshape(patches.shape[:3])


def feature_distance_samples(positions: List[tuple], b: int, methods: Sequence[str],
                             noise_sigma: float, rng: np.random.Generator) -> Dict[str, dict]:
    """Jarak 'sama' (blok sama, dua realisasi derau) dan 'beda' (dua blok acak berbeda lokasi)."""
    patches = _rgb_patches(positions, b)
    g1 = _noisy_gray(patches, noise_sigma, int(rng.integers(1 << 30)))
    g2 = _noisy_gray(patches, noise_sigma, int(rng.integers(1 << 30)))
    perm = rng.permutation(len(positions))
    valid = np.array([positions[k] != positions[p] for k, p in enumerate(perm)])
    out = {}
    for m in methods:
        f1, f2 = features(m, g1, b), features(m, g2, b)
        same = np.linalg.norm(f1 - f2, axis=1)
        diff = np.linalg.norm(f1 - f2[perm], axis=1)[valid]
        out[m] = dict(same=same, diff=diff)
    return out


def gt_components(set_ids: Sequence[str]) -> List[dict]:
    """Luas komponen dan jarak antarpusat terdekat dari mask ground truth citra palsu."""
    rows = []
    for sid in set_ids:
        gt = load_gt(sid) > 0
        n, _, stats, cent = cv2.connectedComponentsWithStats(gt.astype(np.uint8), connectivity=8)
        areas, cents = stats[1:, cv2.CC_STAT_AREA], cent[1:]
        real = areas >= ARTIFACT_PX
        a, c = areas[real], cents[real]
        shift = None
        if len(a) >= 2:
            d = np.linalg.norm(c[:, None] - c[None], axis=2)
            shift = float(d[np.triu_indices(len(a), 1)].min())
        rows.append(dict(set=sid, n_komponen=int(real.sum()), n_artefak=int((~real).sum()),
                         luas_min=int(a.min()), luas_total=int(a.sum()),
                         pergeseran_min=shift))
    return rows


def linear_gain(method: str, b: int) -> float:
    """||W||_F dari pemetaan fitur linear: respons terhadap blok impuls satuan."""
    eye = np.zeros((b * b, b, b), np.float32)
    eye[np.arange(b * b), np.arange(b * b) // b, np.arange(b * b) % b] = 1.0
    w = features(method, eye, b)
    return float(np.sqrt((w.astype(np.float64) ** 2).sum()))


def e6_distances(positions: List[tuple], b: int, methods: Sequence[str],
                 sigmas_rgb: Sequence[float], rng: np.random.Generator) -> List[dict]:
    """Jarak ||f(X+n1) - f(X+n2)|| di domain keabuan, sigma efektif = sigma_rgb / sqrt(3)."""
    patches = _rgb_patches(positions, b)
    gray = to_grayscale(patches.reshape(-1, b, 3), method="intensity").reshape(patches.shape[:3])
    gray = gray.astype(np.float32)
    rows = []
    for s in sigmas_rgb:
        s_eff = s / np.sqrt(3.0)
        n1 = rng.normal(0, s_eff, gray.shape).astype(np.float32)
        n2 = rng.normal(0, s_eff, gray.shape).astype(np.float32)
        for m in methods:
            d = np.linalg.norm(features(m, gray + n1, b) - features(m, gray + n2, b), axis=1)
            rows.append(dict(metode=m, sigma_rgb=s, sigma_efektif=round(float(s_eff), 4),
                             median=float(np.median(d)), p25=float(np.percentile(d, 25)),
                             p75=float(np.percentile(d, 75)),
                             teori=float(np.sqrt(2.0) * s_eff * linear_gain(m, b))))
    return rows
