"""Tests of src/evaluation.py against values computed by hand or by SciPy."""
import numpy as np
import pytest
from scipy import stats

from evaluation import compare, corrected_t, grouped_partitions, holm, mape, metrics


def test_metrics():
    m = metrics([100, 200, 400], [110, 180, 400])
    assert m['mape'] == pytest.approx((10 + 10 + 0) / 3) and m['mape'] == pytest.approx(mape(np.array([100, 200, 400]), [110, 180, 400]))
    assert m['mae'] == pytest.approx(10) and m['rmse'] == pytest.approx(np.sqrt(500 / 3))
    assert m['r2'] == pytest.approx(1 - 500 / np.sum((np.array([100, 200, 400]) - 700 / 3) ** 2))
    assert metrics([1, 2, 3], [2, 2, 2])['r2'] == pytest.approx(0)               # always answering the mean


def test_the_correction_enlarges_the_ordinary_t():
    d = np.random.default_rng(0).normal(-0.3, 1, 100)
    ordinary = stats.ttest_1samp(d, 0)
    t, p = corrected_t(d, folds=10)
    assert t == pytest.approx(ordinary.statistic / np.sqrt(1 + 100 / 9))         # the variance is about 12 times larger
    assert p > ordinary.pvalue
    assert corrected_t(np.zeros(10)) == (0.0, 1.0)


def test_compare_is_paired_and_signed():
    reference = np.linspace(15, 20, 100)
    better = compare(reference, reference - 1 + 0.01 * np.sin(np.arange(100)))
    assert better['difference'] == pytest.approx(-1, abs=0.01) and better['improves'] == 1
    assert better['wilcoxon'] < 1e-10 and better['nadeau_bengio'] < 1e-10
    assert compare(reference, reference)['nadeau_bengio'] == 1


def test_holm():
    np.testing.assert_allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
    assert holm([0.5, 0.9]).max() <= 1


def test_partitions_never_split_a_group():
    groups = np.repeat(np.arange(40), np.arange(40) % 4 + 1)
    parts = grouped_partitions(groups, folds=5, seeds=(1, 2))
    assert len(parts) == 10
    for train, validation in parts:
        assert not set(groups[train]) & set(groups[validation])
    for repetition in (parts[:5], parts[5:]):                                    # each home validates once per repetition
        assert sorted(np.concatenate([v for _, v in repetition])) == list(range(len(groups)))
