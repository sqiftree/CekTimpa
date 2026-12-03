"""Normalisasi dan voting vektor pergeseran pasangan blok."""

import numpy as np

from .collinear import _filter_collinear_cluster
from .lexsort import Candidate


def shift_key(sy: int, sx: int, shift_tol: int) -> tuple[int, int]:
    """Normalisasi arah vektor pergeseran, lalu kelompokkan ke bin selebar ``shift_tol``.

    Satu salinan bisa menghasilkan (dy, dx) atau (−dy, −dx) tergantung urutan dua
    blok, jadi vektor dibalik sampai dy > 0, atau dy = 0 dan dx >= 0, supaya keduanya
    masuk bin yang sama.

    Args:
        sy: Komponen vertikal dy.
        sx: Komponen horizontal dx.
        shift_tol: Lebar bin; 1 berarti tanpa pengelompokan.

    Returns:
        Kunci bin (dy, dx).
    """
    if sy < 0 or (sy == 0 and sx < 0):
        sy, sx = -sy, -sx
    if shift_tol > 1:
        return (int(round(sy / shift_tol) * shift_tol), int(round(sx / shift_tol) * shift_tol))
    return (int(sy), int(sx))


def select_winners(
    candidates: list[Candidate],
    coords: np.ndarray,
    threshold_t: int,
    shift_tol: int,
    reject_collinear: bool,
) -> tuple[list[tuple[int, int]], np.ndarray]:
    """Pilih vektor pergeseran yang didukung paling sedikit T pasangan.

    Paper memilih T dari kandidat {⌈(B + 2)/2⌉, B + 2, 2(B + 2)}, yang diturunkan dari
    Ts = b + 2 Wandji dkk. (2013).

    Args:
        candidates: Daftar ``((i, j), dy, dx)`` dari pencarian kandidat.
        coords: Koordinat (y, x) blok, dipakai filter kolinear.
        threshold_t: Ambang suara T.
        shift_tol: Lebar bin vektor pergeseran.
        reject_collinear: Bila True, vektor yang pasangannya tersusun segaris ditolak.

    Returns:
        Tuple ``(pairs, shifts)``: pasangan unik milik vektor pemenang (urut kemunculan
        pertama vektornya, lalu urut kandidat), dan larik ``int32`` (M, 2) vektor
        pemenang urut suara menurun lalu nilai vektor.
    """
    pairs_by_key: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for pair, sy, sx in candidates:
        pairs_by_key.setdefault(shift_key(sy, sx, shift_tol), []).append(pair)

    winners = {
        key
        for key, pairs in pairs_by_key.items()
        if len(pairs) >= threshold_t
        and (not reject_collinear or _filter_collinear_cluster(pairs, coords))
    }
    if not winners:
        return [], np.empty((0, 2), dtype=np.int32)

    winning_pairs = list(
        dict.fromkeys(
            pair for key, pairs in pairs_by_key.items() if key in winners for pair in pairs
        )
    )
    shifts = np.asarray(
        sorted(winners, key=lambda key: (-len(pairs_by_key[key]), key)), dtype=np.int32
    )
    return winning_pairs, shifts
