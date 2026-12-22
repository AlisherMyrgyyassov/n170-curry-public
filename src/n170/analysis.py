"""Small, dependency-light group-analysis helpers for feature tables."""

from __future__ import annotations

import numpy as np
import pandas as pd


def bh_adjust(p_values: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg adjusted q values."""

    p = np.asarray(p_values, dtype=float)
    if p.ndim != 1:
        raise ValueError("p_values must be one-dimensional")
    q = np.full_like(p, np.nan)
    valid = np.isfinite(p)
    if not valid.any():
        return q

    pv = p[valid]
    order = np.argsort(pv)
    ranked = pv[order]
    m = len(ranked)
    adjusted = ranked * m / np.arange(1, m + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    adjusted = np.minimum(adjusted, 1.0)
    out = np.empty_like(pv)
    out[order] = adjusted
    q[valid] = out
    return q


def roc_auc(y_true: np.ndarray, score: np.ndarray) -> float:
    """Unadjusted ROC AUC. Lower scores are expected to indicate the positive class."""

    from sklearn.metrics import roc_auc_score

    y = np.asarray(y_true, dtype=int)
    s = np.asarray(score, dtype=float)
    if len(np.unique(y)) != 2:
        raise ValueError("roc_auc requires two outcome classes")
    return float(roc_auc_score(y, s))


def group_summary(
    frame: pd.DataFrame,
    feature: str,
    group: str,
    positive_label: int = 1,
) -> dict[str, float]:
    """Mean (SD), difference and unadjusted AUC for one feature."""

    data = frame[[feature, group]].dropna()
    y = data[group].astype(int).to_numpy()
    x = data[feature].astype(float).to_numpy()
    means = {label: float(x[y == label].mean()) for label in (0, 1) if (y == label).any()}
    return {
        "n": int(len(data)),
        "mean_no": means.get(0, float("nan")),
        "mean_yes": means.get(1, float("nan")),
        "difference": means.get(1, float("nan")) - means.get(0, float("nan")),
        "auc": roc_auc(y == positive_label, x),
    }
