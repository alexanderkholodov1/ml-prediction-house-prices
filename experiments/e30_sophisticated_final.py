"""E30 · Final figures of the sophisticated model of E29, already chosen and frozen (nothing is chosen here).

A. Validation comparable with the notebook: the sophisticated and the conservative models trained with the 1 409 homes, on
   the same 100 partitions of E22 (10 × 10 GroupKFold, seeds 42 + r), paired. The conservative one must give ~17.5 %.
B. Test set: only if `EVALUATE_TEST_SOPHISTICATED=1` is set. Both models are trained on the whole training set and
   evaluated once on `test_2026-12-10.csv`. The final model does not change because of this result.

Sophisticated (E29): XGBoost + LightGBM averaged in log, weights 1/√price, municipal land value, OpenStreetMap distances,
latitude and longitude, Portal C rows in training, without the neighbors' price per m² or the filter.
Usage: `python experiments/e30_sophisticated_final.py`.

Part A leaves out the homes that Portal C may share with the validation part (src/matching.py). The published figures of part B are
prior to that exclusion (docs/experiments.md).
"""
import json
import os
import sys
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder

warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
import model  # noqa: E402
from evaluation import JOBS, compare, grouped_partitions, metrics  # noqa: E402
from location import load_external, location_features  # noqa: E402
from matching import copies, without_copies  # noqa: E402
from paths import CATEGORY_ORDER, DATA, OUT, PREVIOUS_VERSION, TEST_FILE, TRAIN_FILE, private, saved  # noqa: E402

SEED = 42
EVALUATE_TEST = os.environ.get('EVALUATE_TEST_SOPHISTICATED') == '1'
E21 = json.load(open(saved('e21_results.json'), encoding='utf-8'))['results']
XGB = {**dict(objective='reg:absoluteerror'), **E21['XGBoost · tuned']['params'], 'n_jobs': 1, 'random_state': SEED}
LGBM = {**dict(subsample_freq=1, verbose=-1), **E21['LightGBM · tuned']['params'], 'n_jobs': 1, 'random_state': SEED}

# ---------------------------------------------------------------- data (the test set is read only if EVALUATE_TEST)
df = pd.read_csv(DATA / 'processed' / TRAIN_FILE)
N = len(df)
previous = pd.read_csv(private('processed', f'train_{PREVIOUS_VERSION}.csv'))
extra_c = previous[previous.source == 'portal_c'].copy()
extra_c['group_id'] = 'previous_' + extra_c.group_id.astype(str)   # its numbers mean nothing in this version
parts = [df, extra_c.reindex(columns=df.columns)]
if EVALUATE_TEST:
    test = pd.read_csv(DATA / 'processed' / TEST_FILE)
    assert not set(test.group_id.astype(str)) & set(df.group_id.astype(str))
    parts.append(test.reindex(columns=df.columns))
everything = pd.concat(parts, ignore_index=True)
EXTRA = np.arange(N, N + len(extra_c))
TEST = np.arange(N + len(extra_c), len(everything))
zones, osm = load_external(private('raw', 'external', 'land_value_zones.geojson'),
                          private('raw', 'external', 'osm_valleys.json'))
U = location_features(everything.latitude, everything.longitude, zones, osm).drop(columns='land_zone_name')
U['log_land_value'] = np.log(U.land_value_m2 * everything.area_m2)
LOCATION = ['land_value_m2', 'log_land_value'] + [c for c in U.columns if c.startswith(('km_', 'n_'))] + ['latitude', 'longitude']
X = pd.concat([model.prepare(everything), U], axis=1)
y = everything.price_usd.to_numpy(float)
G = X.group_id.to_numpy()
COPIES = copies(extra_c, everything.drop(index=EXTRA))


def build(fam):
    """Pipeline of the sophisticated model (one family): no neighbors, no filter, with the location features."""
    from lightgbm import LGBMRegressor
    from xgboost import XGBRegressor
    pre = ColumnTransformer([
        ('areas', Pipeline([('log', FunctionTransformer(np.log1p, feature_names_out='one-to-one')),
                            ('imp', SimpleImputer(strategy='median', add_indicator=True))]), model.AREAS),
        ('num', SimpleImputer(strategy='median', add_indicator=True), model.NUMERIC + model.KEYWORDS + LOCATION),
        ('cat', OneHotEncoder(categories=CATEGORY_ORDER, handle_unknown='ignore', min_frequency=5, sparse_output=False), model.CATEGORICAL)])
    est = XGBRegressor(**XGB) if fam == 'xgb' else LGBMRegressor(**LGBM)
    return TransformedTargetRegressor(regressor=Pipeline([('pre', pre), ('model', est)]),
                                      func=np.log, inverse_func=np.exp, check_inverse=False)


def sophisticated(tr, te):
    tr = np.concatenate([tr, EXTRA[without_copies(COPIES, G[te])]])   # Portal C: without possible copies of the evaluated homes
    w = 1 / np.sqrt(y[tr])
    lp = [np.log(build(f).fit(X.iloc[tr], y[tr], model__sample_weight=w / w.mean()).predict(X.iloc[te]))
          for f in ('xgb', 'lgbm')]
    return np.exp(np.mean(lp, axis=0))


def conservative(tr, te):
    from xgboost import XGBRegressor
    return model.pipeline(XGBRegressor(**XGB), percentile=70).fit(X.iloc[tr], y[tr]).predict(X.iloc[te])


# ---------------------------------------------------------------- A. the 100 partitions of E22
P = grouped_partitions(G[:N])
print(f'A. {N} homes · {len(P)} partitions (those of E22) · Portal C {len(EXTRA)} in training only', flush=True)
R = {}
for name, f in (('conservative', conservative), ('sophisticated', sophisticated)):
    pred = Parallel(n_jobs=JOBS)(delayed(f)(tr, te) for tr, te in P)
    R[name] = pd.DataFrame([metrics(y[te], p) for p, (_, te) in zip(pred, P)])
    m = R[name].mean()
    print(f'  {name:<12} MAPE {m.mape:6.2f} % | MAE USD {m.mae:,.0f} | RMSE USD {m.rmse:,.0f} | R² {m.r2:.3f}',
          flush=True)
output = {'validation': {k: v.to_dict('list') for k, v in R.items()}}
for met in ('mape', 'mae', 'rmse'):
    c = compare(R['conservative'][met], R['sophisticated'][met])
    print(f'  {met.upper():<5} sophisticated − conservative: {c["difference"]:+,.2f} | improves in {100 * c["improves"]:3.0f} % | '
          f'Wilcoxon p = {c["wilcoxon"]:.2g} | Nadeau–Bengio p = {c["nadeau_bengio"]:.2g}',
          flush=True)

# ---------------------------------------------------------------- B. test set (only if EVALUATE_TEST_SOPHISTICATED=1)
if EVALUATE_TEST:
    tr = np.arange(N)
    yp = y[TEST]
    pc, ps = conservative(tr, TEST), sophisticated(tr, TEST)
    output['train'] = {}
    for name, f in (('conservative', conservative), ('sophisticated', sophisticated)):   # error on data already seen
        m = metrics(y[tr], f(tr, tr))
        output['train'][name] = m
        print(f'B. TRAINING · {name:<12} MAPE {m["mape"]:.2f} % | MAE USD {m["mae"]:,.0f} | '
              f'RMSE USD {m["rmse"]:,.0f} | R² {m["r2"]:.3f}', flush=True)
    output['test'] = {}
    for name, p in (('conservative', pc), ('sophisticated', ps)):
        m = metrics(yp, p)
        output['test'][name] = m
        print(f'B. TEST · {name:<12} MAPE {m["mape"]:.2f} % | MAE USD {m["mae"]:,.0f} | RMSE USD {m["rmse"]:,.0f} | '
              f'R² {m["r2"]:.3f}', flush=True)
    ec, es = np.abs(pc - yp) / yp, np.abs(ps - yp) / yp
    codes, uniques = pd.factorize(pd.Series(G[TEST]))
    rng = np.random.default_rng(SEED)
    diffs = []
    for _ in range(2000):
        rows = np.concatenate([np.flatnonzero(codes == k) for k in rng.integers(0, len(uniques), len(uniques))])
        diffs.append(100 * (es[rows].mean() - ec[rows].mean()))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    print(f'B. MAPE difference on the test: {100 * (es.mean() - ec.mean()):+.2f} points, 95 % CI by bootstrap of '
          f'groups [{lo:+.2f}, {hi:+.2f}]', flush=True)
    output['test']['difference_ci95'] = [lo, hi]
OUT.mkdir(parents=True, exist_ok=True)
with open(os.path.join(OUT, 'e30_results' + ('_test' if EVALUATE_TEST else '') + '.json'), 'w', encoding='utf-8') as fh:
    json.dump(output, fh, indent=1, default=float)
print('END E30', flush=True)
