"""Tests of src/neighbors.py: the neighbors variable never contains the price of the home itself."""

import numpy as np
import pandas as pd

from neighbors import NeighborsPriceM2


def data(n=40, seed=0):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({'latitude': -0.2 + rng.normal(0, 0.01, n), 'longitude': -78.4 + rng.normal(0, 0.01, n),
                      'area_covered_m2': rng.uniform(80, 300, n), 'area_m2': rng.uniform(80, 300, n),
                      'group_id': [f'g{i}' for i in range(n)]})
    price = X['area_covered_m2'] * 1500 * rng.uniform(0.8, 1.2, n)
    return X, np.log(price.to_numpy())


def test_training_never_uses_own_price():
    X, y = data()
    base = NeighborsPriceM2(k=5).fit_transform(X, y)['neighbors_price_m2']
    y2 = y.copy()
    y2[0] += 5  # home 0 now costs ~150 times more
    changed = NeighborsPriceM2(k=5).fit_transform(X, y2)['neighbors_price_m2']
    assert base[0] == changed[0]  # its own variable does not learn about its price


def test_excludes_own_group():
    X, y = data()
    X.loc[1, ['latitude', 'longitude']] = X.loc[0, ['latitude', 'longitude']].to_numpy()  # twin at the same point
    X.loc[1, 'group_id'] = X.loc[0, 'group_id']
    y2 = y.copy()
    y2[1] += 5
    a = NeighborsPriceM2(k=5).fit_transform(X, y)['neighbors_price_m2'][0]
    b = NeighborsPriceM2(k=5).fit_transform(X, y2)['neighbors_price_m2'][0]
    assert a == b  # the twin in the same group does not count as a neighbor


def test_prediction_only_looks_at_training():
    X, y = data(60)
    step = NeighborsPriceM2(k=5).fit(X.iloc[:40], y[:40])
    new = X.iloc[40:].copy()
    v = step.transform(new)['neighbors_price_m2']
    assert v.notna().all() and 'group_id' not in step.transform(new)


def test_no_coordinates_stays_missing():
    X, y = data()
    X.loc[3, ['latitude', 'longitude']] = np.nan
    v = NeighborsPriceM2(k=5).fit_transform(X, y)['neighbors_price_m2']
    assert np.isnan(v[3]) and v.drop(index=3).notna().all()
