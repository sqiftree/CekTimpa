from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from experiments.paper.lib.attacks import (apply_gamma_correction, apply_gaussian_blur,
                                           apply_gaussian_noise, apply_histogram_equalization,
                                           apply_jpeg_compression, apply_salt_pepper_noise)

PAPER_DIR = Path(__file__).resolve().parents[1]
ROOT = PAPER_DIR.parents[1]
DATA_DIR = PAPER_DIR / "data"
RESULTS_DIR = PAPER_DIR / "results"
FIGURES_DIR = PAPER_DIR / "figures"
COMOFOD_README = ROOT / "data" / "benchmark" / "CoMoFoD" / "readme.txt"

SEED = 1000
TUNE_FRAC = 0.7

METHODS = ["A", "GS", "DCT", "SIFT"]
BLOCK_METHODS = ["A", "GS", "DCT"]
# Nama fitur di src/: GS (Gaussian) diimplementasikan sebagai fitur "B".
SRC_FEATURE = {"A": "A", "GS": "B", "DCT": "DCT"}

# Parameter tetap (lihat EXPERIMENT.md §5). Yang disetel diisi dari best_config.json.
BLOCK_FIXED = dict(stride=1, shift_tol=1, match_method="lexsort", g_sub=4,
                   g_samples=4, n_coeffs=16, gaussian_sigma=1.0)
SIFT_FIXED = dict(contrast_threshold=0.015, edge_threshold=8.0, n_octave_layers=3,
                  sigma=1.6)


@dataclass
class Sample:
    set_id: str
    label: int                 # 1 = palsu (_F), 0 = asli (_O)
    image: np.ndarray          # RGB uint8
    gt_mask: np.ndarray        # 0/255; kosong untuk citra asli

    @property
    def sample_id(self) -> str:
        return f"{self.set_id}_{'F' if self.label else 'O'}"


def _read_rgb(path: Path) -> np.ndarray:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def read_mask(path: Path) -> np.ndarray:
    m = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if m is None:
        raise FileNotFoundError(path)
    return np.where(m >= 128, 255, 0).astype(np.uint8)


def set_paths(set_id: str, data_dir: Path = DATA_DIR) -> Dict[str, Path]:
    return {"F": data_dir / "images" / "forged" / f"{set_id}_F.png",
            "O": data_dir / "images" / "original" / f"{set_id}_O.png",
            "B": data_dir / "masks" / f"{set_id}_B.png",
            "M": data_dir / "masks" / f"{set_id}_M.png"}


def list_sets(data_dir: Path = DATA_DIR) -> List[str]:
    found = (re.match(r"^(\d{3})_F$", p.stem) for p in (data_dir / "images" / "forged").iterdir())
    return sorted(m.group(1) for m in found if m)


def load_gt(set_id: str, mask_mode: str = "B", data_dir: Path = DATA_DIR) -> np.ndarray:
    paths = set_paths(set_id, data_dir)
    if mask_mode == "union":
        return np.maximum(read_mask(paths["B"]), read_mask(paths["M"]))
    return read_mask(paths[mask_mode])


def load_sample(set_id: str, label: int, mask_mode: str = "B",
                data_dir: Path = DATA_DIR) -> Sample:
    paths = set_paths(set_id, data_dir)
    image = _read_rgb(paths["F" if label else "O"])
    gt = load_gt(set_id, mask_mode, data_dir) if label else np.zeros(image.shape[:2], np.uint8)
    return Sample(set_id, label, image, gt)


def split_set_ids(set_ids: Sequence[str], seed: int = SEED,
                  tune_frac: float = TUNE_FRAC) -> Tuple[List[str], List[str]]:
    """Bagi per set (pasangan _F/_O tidak terpisah): tune_frac untuk penyetelan, sisanya uji."""
    keys = sorted(set_ids)
    perm = np.random.default_rng(seed).permutation(len(keys))
    n_tune = int(round(tune_frac * len(keys)))
    tune = sorted(keys[i] for i in perm[:n_tune])
    test = sorted(keys[i] for i in perm[n_tune:])
    return tune, test


def split_by_source(samples: List[Sample], subset: str, seed: int = SEED,
                    tune_frac: float = TUNE_FRAC) -> List[Sample]:
    if subset == "all":
        return samples
    tune, _ = split_set_ids({s.set_id for s in samples}, seed, tune_frac)
    tune = set(tune)
    return [s for s in samples if (s.set_id in tune) == (subset == "tune")]


def parse_comofod_readme(path: Path = COMOFOD_README) -> Dict[str, str]:
    """Kategori per nomor set menurut judul bagian di readme.txt resmi CoMoFoD."""
    names = {"TRANSLATION": "translasi", "ROTATION": "rotasi", "SCALING": "skala",
             "DISTORTION": "distorsi", "COMBINATION": "kombinasi"}
    current, out = None, {}
    for line in path.read_text(errors="replace").splitlines():
        head = line.strip().upper()
        if head in names:
            current = names[head]
            continue
        m = re.match(r"^(\d{3})\s", line)
        if m and current:
            out[m.group(1)] = current
    return out


@dataclass
class Condition:
    scenario: str
    name: str
    level: str
    attack: str = "none"
    attack_args: Dict[str, float] = field(default_factory=dict)
    prefilter: str = "none"


ATTACKS = {
    "none": lambda img, seed, **k: img,
    "gaussian_noise": lambda img, seed, sigma: apply_gaussian_noise(img, sigma=sigma, seed=seed),
    "salt_pepper": lambda img, seed, amount: apply_salt_pepper_noise(img, amount=amount, seed=seed),
    "gaussian_blur": lambda img, seed, sigma: apply_gaussian_blur(img, sigma=sigma),
    "jpeg": lambda img, seed, quality: apply_jpeg_compression(img, quality=int(quality)),
    "gamma": lambda img, seed, gamma: apply_gamma_correction(img, gamma=gamma),
    "hist_eq": lambda img, seed, **k: apply_histogram_equalization(img),
}


def apply_attack(cond: Condition, img: np.ndarray, seed: int) -> np.ndarray:
    return ATTACKS[cond.attack](img, seed, **cond.attack_args)


def apply_prefilter(img: np.ndarray, kind: str) -> np.ndarray:
    if kind == "median":
        return cv2.medianBlur(img, 3)
    if kind == "gaussian":
        return cv2.GaussianBlur(img, (0, 0), 1.0)
    return img


def build_conditions(scenario: str) -> List[Condition]:
    if scenario == "e1":
        return [Condition("e1", "bersih", "0")]
    if scenario == "e3":
        return ([Condition("e3", "derau_gaussian", str(s), "gaussian_noise", dict(sigma=s))
                 for s in (2, 5, 10, 20)]
                + [Condition("e3", "salt_pepper", str(a), "salt_pepper", dict(amount=a))
                   for a in (0.01, 0.02, 0.05)]
                + [Condition("e3", "blur_gaussian", str(s), "gaussian_blur", dict(sigma=s))
                   for s in (0.5, 1.0, 1.5, 2.0)]
                + [Condition("e3", "jpeg", str(q), "jpeg", dict(quality=q))
                   for q in (90, 70, 50, 30)])
    if scenario == "e4":
        return ([Condition("e4", "gamma", str(g), "gamma", dict(gamma=g)) for g in (0.7, 1.3, 1.6)]
                + [Condition("e4", "ekualisasi_histogram", "1", "hist_eq")])
    if scenario == "e5":
        noises = [("salt_pepper", "0.02", "salt_pepper", dict(amount=0.02)),
                  ("derau_gaussian", "10", "gaussian_noise", dict(sigma=10))]
        return [Condition("e5", f"{nm}+{pf}", lv, atk, kw, prefilter=pf)
                for nm, lv, atk, kw in noises for pf in ("tanpa", "median", "gaussian")]
    raise ValueError(f"skenario tidak dikenal: {scenario}")


def method_config(method: str, best: Dict[str, dict]) -> dict:
    """Konfigurasi lengkap src/ untuk satu metode dari best_config.json."""
    tuned = best[method]
    if method == "SIFT":
        return dict(SIFT_FIXED, **tuned)
    b = int(tuned["block_size"])
    return dict(BLOCK_FIXED, feature=SRC_FEATURE[method], window=b, **tuned)


def attack_seed(set_id: str, cond_index: int, seed: int = SEED) -> int:
    return seed + int(set_id) * 100 + cond_index
