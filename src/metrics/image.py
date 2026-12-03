"""Metrik klasifikasi tingkat citra (palsu atau asli)."""

import numpy as np
from numpy.typing import ArrayLike

from .binary import _binary_metrics, _divide


def calculate_image_metrics(
    predictions: ArrayLike, true_labels: ArrayLike
) -> dict[str, int | float]:
    """Hitung metrik tingkat citra dari label palsu (1) dan asli (0).

    Args:
        predictions: Label prediksi per citra, satu dimensi, bernilai 0 atau 1.
        true_labels: Label sebenarnya per citra, satu dimensi, bernilai 0 atau 1.

    Returns:
        Metrik dari matriks konfusi ditambah ``tpr``, ``fpr``, ``accuracy``, dan
        ``balanced_accuracy``. ``balanced_accuracy`` bernilai NaN bila hanya satu kelas
        yang ada pada ``true_labels``.

    Raises:
        ValueError: Bila label tidak satu dimensi atau tidak biner.
    """
    predictions, true_labels = np.asarray(predictions), np.asarray(true_labels)
    if predictions.ndim != 1 or true_labels.ndim != 1:
        raise ValueError("image labels must be one-dimensional")
    if not np.isin(predictions, [0, 1]).all() or not np.isin(true_labels, [0, 1]).all():
        raise ValueError("image labels must be binary")
    metrics = _binary_metrics(predictions, true_labels)
    metrics["tpr"] = metrics["recall"]
    metrics["fpr"] = _divide(metrics["fp"], metrics["fp"] + metrics["tn"])
    metrics["accuracy"] = _divide(metrics["tp"] + metrics["tn"], len(predictions))
    has_both_classes = metrics["tp"] + metrics["fn"] and metrics["tn"] + metrics["fp"]
    metrics["balanced_accuracy"] = (
        (metrics["tpr"] + 1 - metrics["fpr"]) / 2 if has_both_classes else float("nan")
    )
    return metrics
