"""How every model of the project is measured and compared: one implementation, used by the experiments and checked by the tests.

- `metrics`: errors on the original price scale.
- `corrected_t`: the t test of Nadeau and Bengio (2003). The partitions of a cross-validation share most of their training
  homes, so their differences are not independent and an ordinary test gives p values that are too small. The correction
  enlarges the variance by validation / training: 1/9 with 10 folds, 1/4 with 5.
- `compare`: the paired comparison of two models on the same partitions.
- `holm`: correction for making several comparisons at once.
- `grouped_partitions`: repeated cross-validation in which a group is never on both sides.
- `JOBS`: how many folds are measured in parallel, set with the HOUSE_PRICES_JOBS environment variable.
"""
import os

import numpy as np
from scipy import stats
from sklearn.model_selection import GroupKFold

# Folds measured at the same time (each model uses one thread). Lower it to leave the machine free.
JOBS = int(os.environ.get('HOUSE_PRICES_JOBS') or min(10, os.cpu_count() or 4))


def metrics(y, p):
    """MAPE (%), MAE and RMSE (USD) and R², on the original price scale."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    e = p - y
    return dict(mape=100 * np.mean(np.abs(e) / y), mae=np.mean(np.abs(e)), rmse=np.sqrt(np.mean(e ** 2)),
                r2=1 - np.sum(e ** 2) / np.sum((y - np.mean(y)) ** 2))


def mape(y, p):
    return 100 * np.mean(np.abs(np.asarray(p) - y) / y)


def corrected_t(d, folds=10):
    """(t, two-sided p) of the mean of the paired differences `d`, one per partition."""
    d = np.asarray(d, float)
    variance = d.var(ddof=1)
    if variance == 0:
        return 0.0, 1.0
    t = d.mean() / np.sqrt((1 / len(d) + 1 / (folds - 1)) * variance)
    return float(t), float(2 * stats.t.sf(abs(t), len(d) - 1))


def compare(reference, variant, folds=10):
    """Variant − reference, partition by partition. Negative: the variant has less error."""
    d = np.asarray(variant, float) - np.asarray(reference, float)
    return dict(difference=float(d.mean()), improves=float((d < 0).mean()),
                wilcoxon=float(stats.wilcoxon(d).pvalue) if np.any(d) else 1.0, nadeau_bengio=corrected_t(d, folds)[1])


def holm(p_values):
    """Adjusted p values, in the order they were given."""
    p = np.asarray(p_values, float)
    order, adjusted, previous = np.argsort(p), np.empty(len(p)), 0.0
    for rank, i in enumerate(order):
        previous = max(previous, min(1.0, (len(p) - rank) * p[i]))
        adjusted[i] = previous
    return adjusted


def grouped_partitions(groups, folds=10, seeds=range(42, 52)):
    """One repetition per seed: [(training positions, validation positions), ...]."""
    groups = np.asarray(groups)
    return [pair for seed in seeds for pair in GroupKFold(n_splits=folds, shuffle=True, random_state=seed).split(groups, groups=groups)]
