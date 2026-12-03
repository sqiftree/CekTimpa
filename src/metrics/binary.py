"""Matriks konfusi biner yang dipakai bersama oleh metrik piksel dan metrik citra."""

import numpy as np
from numpy.typing import ArrayLike


def _divide(numerator: float, denominator: float) -> float:
    """Bagi dua bilangan; hasilnya 0,0 bila penyebutnya nol."""
    return float(numerator / denominator) if denominator else 0.0


def _binary_metrics(prediction: ArrayLike, truth: ArrayLike) -> dict[str, int | float]:
    """Hitung TP, FP, FN, TN dan metrik turunannya dari dua larik biner.

    Nilai bukan nol dianggap positif. Pembagian dengan nol menghasilkan 0,0, termasuk
    pada kasus prediksi dan acuan sama-sama kosong.

    Args:
        prediction: Larik prediksi.
        truth: Larik acuan dengan shape yang sama.

    Returns:
        Kamus berisi ``tp``, ``fp``, ``fn``, ``tn``, ``total``, ``specificity``,
        ``precision``, ``recall``, ``f1``, dan ``iou``.

    Raises:
        ValueError: Bila shape berbeda atau larik kosong.
    """
    prediction, truth = np.asarray(prediction), np.asarray(truth)
    if prediction.shape != truth.shape or prediction.size == 0:
        raise ValueError("prediction and truth must have equal, nonempty shapes")
    prediction, truth = prediction != 0, truth != 0
    tp = int(np.count_nonzero(prediction & truth))
    fp = int(np.count_nonzero(prediction & ~truth))
    fn = int(np.count_nonzero(~prediction & truth))
    tn = int(np.count_nonzero(~prediction & ~truth))
    return dict(
        tp=tp,
        fp=fp,
        fn=fn,
        tn=tn,
        total=prediction.size,
        specificity=_divide(tn, tn + fp),
        precision=_divide(tp, tp + fp),
        recall=_divide(tp, tp + fn),
        f1=_divide(2 * tp, 2 * tp + fp + fn),
        iou=_divide(tp, tp + fp + fn),
    )
