"""Agregasi metrik, bootstrap, dan format angka untuk tabel/gambar paper."""
from __future__ import annotations

from typing import Iterable, List, Optional

import numpy as np
import pandas as pd


def pooled(df: pd.DataFrame, keys: List[str]) -> pd.DataFrame:
    """F1 gabungan (TP/FP/FN dijumlahkan, termasuk citra asli), F1 rerata citra palsu, FPR citra."""
    def one(g):
        tp, fp, fn = g.TP.sum(), g.FP.sum(), g.FN.sum()
        palsu, asli = g[g.label == 1], g[g.label == 0]
        return pd.Series(dict(
            n_palsu=len(palsu), n_asli=len(asli), TP=tp, FP=fp, FN=fn,
            F1_gabungan=2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0,
            F1_rerata_palsu=palsu.F1.mean() if len(palsu) else np.nan,
            TPR_citra=palsu.terdeteksi.mean() if len(palsu) else np.nan,
            FPR_citra=asli.terdeteksi.mean() if len(asli) else np.nan))
    return df.groupby(keys, dropna=False).apply(one, include_groups=False).reset_index()


def bootstrap_ci(values: Iterable[float], n_boot: int = 2000, seed: int = 1000,
                 alpha: float = 0.05) -> tuple:
    """Selang kepercayaan persentil untuk rerata (Efron & Tibshirani 1993)."""
    v = np.asarray(list(values), float)
    if v.size == 0:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, v.size, (n_boot, v.size))].mean(1)
    return (float(np.percentile(means, 100 * alpha / 2)), float(np.percentile(means, 100 * (1 - alpha / 2))))


def koma(x, nd: int = 2) -> str:
    """Format desimal Indonesia: 0.513 -> '0,51'."""
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "–"
    if isinstance(x, (int, np.integer)):
        return f"{x:,}".replace(",", ".")
    return f"{x:.{nd}f}".replace(".", ",")


def koma_formatter(nd: Optional[int] = None):
    from matplotlib.ticker import FuncFormatter

    def f(x, _):
        s = f"{x:.{nd}f}" if nd is not None else f"{x:g}"
        return s.replace(".", ",")
    return FuncFormatter(f)


def to_booktabs(df: pd.DataFrame, caption: str, label: str, align: Optional[str] = None) -> str:
    cols = list(df.columns)
    align = align or "l" + "r" * (len(cols) - 1)
    esc = lambda s: str(s).replace("_", r"\_").replace("%", r"\%").replace("&", r"\&")
    lines = [r"\begin{table}[t]", r"\centering", rf"\caption{{{caption}}}", rf"\label{{{label}}}",
             rf"\begin{{tabular}}{{{align}}}", r"\toprule", " & ".join(esc(c) for c in cols) + r" \\",
             r"\midrule"]
    lines += [" & ".join(esc(v) for v in row) + r" \\" for row in df.astype(str).values]
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines) + "\n"
