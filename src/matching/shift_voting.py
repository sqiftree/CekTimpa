"""Normalisasi dan voting vektor pergeseran pasangan blok."""

import numpy as np

from .collinear import _filter_collinear_cluster
from .lexsort import Candidate


def shift_key(sy: int, sx: int, shift_tol: int) -> tuple[int, int]:
    """Normalisasi arah vektor pergeseran, lalu kelompokkan ke bin selebar ``shift_tol``.

    Rujukan: paper eq:shift_vector.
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

    Rujukan: paper eq:vote_thresh; Christlein dkk. (2012), Wandji dkk. (2013).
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
