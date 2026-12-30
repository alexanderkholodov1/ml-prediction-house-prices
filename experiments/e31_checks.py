"""E31: checks of the final model, already chosen. Nothing is decided here: they measure what the report claims.

Training data only, on 50 partitions that no other experiment used (5 repetitions × 10 folds, seeds 5000 to 5004). They are
new partitions of the same homes: they do not remove the optimism of having chosen variables and parameters on those homes.
1. Simple references: price per m² of the sector and type × area, and a linear model (Ridge) with the same variables.
2. What each group of variables contributes: the model is trained again without it (permutation asks something else: how
   much an already trained model leans on a variable).
3. Do the weights 1/√price help, or do they only lower the predictions? The MAPE rewards predicting low, so each version is
   compared as it is and multiplied by its best constant.
4. Homes of the same building on both sides: the same model with the homes of one exact point always together.
5. Prediction interval: one width for all the homes, or one for each level of predicted price.
Usage: `python experiments/e31_checks.py`.
"""
import json
import os
import sys
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
import model  # noqa: E402
from evaluation import JOBS, corrected_t, grouped_partitions  # noqa: E402
from paths import DATA, OUT, TRAIN_FILE, VERSION, saved  # noqa: E402

SEED = 42
CONFIG = json.load(open(saved(f'final_config_{VERSION}.json'), encoding='utf-8'))['final']
XGB = {k: v for k, v in CONFIG['XGBoost'].items() if k != 'percentile'}
RF = {k: v for k, v in CONFIG['Random Forest'].items() if k != 'percentile'}
PCT, PCT_RF = CONFIG['XGBoost']['percentile'], CONFIG['Random Forest']['percentile']

df = pd.read_csv(DATA / 'processed' / TRAIN_FILE)
X, y = model.prepare(df), df.price_usd.to_numpy(float)
G = X.group_id.to_numpy()


def xgboost(drop=(), percentile=PCT):
    return model.pipeline(XGBRegressor(**XGB, n_jobs=1, random_state=SEED), percentile, drop=drop)


def ridge():
    linear = Pipeline([('scale', StandardScaler()), ('ridge', Ridge(alpha=10))])
    return model.pipeline(linear, 100)


def price_per_m2(tr, te):
    """Median price per m² of the sector and type in training, times the area: what anyone can do with a calculator."""
    area = df.area_covered_m2.fillna(df.area_m2)
    area = area.fillna(area.iloc[tr].median())
    kind = df.sector + ' ' + df.property_type
    rate = pd.Series(y / area.to_numpy()).iloc[tr]
    return (kind.iloc[te].map(rate.groupby(kind.iloc[tr]).median()).fillna(rate.median()) * area.iloc[te]).to_numpy()


VARIANTS = {
    'final model': xgboost,
    'Random Forest': lambda: model.pipeline(RandomForestRegressor(**{'n_estimators': 500, **RF}, n_jobs=1, random_state=SEED), PCT_RF),
    'Ridge, same variables': ridge,
    'without the filter': lambda: xgboost(percentile=100),
    'without the neighbors': lambda: xgboost(['neighbors_price_m2']),
    'without the keywords': lambda: xgboost(model.KEYWORDS),
    'without bedrooms and parking spaces': lambda: xgboost(['bedrooms', 'parking_spaces']),
    'without the covered area': lambda: xgboost(['area_covered_m2']),
    'without the total area': lambda: xgboost(['area_m2']),
    'without any area': lambda: xgboost(model.AREAS),
}


def predict(name, tr, te, weighted=False):
    if name == 'price per m² × area':
        return price_per_m2(tr, te)
    if name == 'median price':
        return np.full(len(te), np.median(y[tr]))
    w = 1 / np.sqrt(y[tr])
    return VARIANTS[name]().fit(X.iloc[tr], y[tr], **({'model__sample_weight': w / w.mean()} if weighted else {})).predict(X.iloc[te])


def run(name, P, **kw):
    return Parallel(n_jobs=JOBS)(delayed(predict)(name, tr, te, **kw) for tr, te in P)


def mape(pred, P, factor=1.0):
    return np.array([100 * np.mean(np.abs(factor * p - y[te]) / y[te]) for p, (_, te) in zip(pred, P)])


def by_repetition(pred, P):
    """One row per repetition, with the prediction of every home."""
    out = np.full((len(P) // 10, len(y)), np.nan)
    for k, (p, (_, te)) in enumerate(zip(pred, P)):
        out[k // 10, te] = p
    return out


# ---------------------------------------------------------------- 1 and 2. references and contribution of each group
P = grouped_partitions(G, seeds=range(5000, 5005))
output, PRED = {'variants': {}}, {}
for name in ['median price', 'price per m² × area', *VARIANTS]:
    PRED[name] = run(name, P)
for name, pred in PRED.items():
    m, d = mape(pred, P), mape(pred, P) - mape(PRED['final model'], P)
    ape = 100 * np.abs(by_repetition(pred, P) - y) / y
    row = {'mape': m.mean(), 'median': np.median(ape), 'mae': np.mean(ape * y / 100), 'difference': d.mean(),
           'nadeau_bengio_p': corrected_t(d)[1] if d.any() else None}
    output['variants'][name] = row
    print(f'{name:<38} MAPE {row["mape"]:6.2f} % | median {row["median"]:5.2f} % | MAE USD {row["mae"]:9,.0f} | '
          f'against the final model {row["difference"]:+6.2f} (p = {row["nadeau_bengio_p"] or 1:.3f})', flush=True)

# ---------------------------------------------------------------- 3. weights, or lower predictions
P3 = grouped_partitions(G, seeds=(6000, 6001))
factors = np.round(np.arange(0.90, 1.051, 0.01), 2)
output['weights'], kept = {}, {}
for label, weighted in (('without weights', False), ('weights 1/√price', True)):
    pred = run('final model', P3, weighted=weighted)
    curve = np.array([mape(pred, P3, f) for f in factors])
    k = curve.mean(axis=1).argmin()
    kept[label] = curve[list(factors).index(1.0)], curve[k]
    output['weights'][label] = {'mape': kept[label][0].mean(), 'best_factor': factors[k], 'mape_with_factor': kept[label][1].mean()}
    print(label, output['weights'][label], flush=True)
for key, i in (('as they are', 0), ('each with its factor', 1)):
    d = kept['weights 1/√price'][i] - kept['without weights'][i]
    output['weights'][key] = {'difference': d.mean(), 'nadeau_bengio_p': corrected_t(d)[1]}
    print(f'  weights − no weights, {key}: {d.mean():+.2f} (p = {corrected_t(d)[1]:.2f})', flush=True)
output['factor_curve'] = {str(f): mape(PRED['final model'], P, f).mean() for f in factors}

# ---------------------------------------------------------------- 4. homes of one building, always together
parent = {}


def root(x):
    parent.setdefault(x, x)
    while parent[x] != x:
        x = parent[x]
    return x


for group, lat, lon in zip(G, df.latitude, df.longitude):
    root(group)
    if pd.notna(lat):
        parent[root(f'point {lat:.5f} {lon:.5f}')] = root(group)
building = np.array([root(g) for g in G])
size = lambda g: pd.Series(g).map(pd.Series(g).value_counts()).to_numpy()  # noqa: E731
split = size(building) > size(G)                 # homes whose building could be on both sides
P4 = grouped_partitions(building, seeds=range(5000, 5003))
output['building'] = {'homes_affected': int(split.sum()), 'groups': len(set(G)), 'groups_by_building': len(set(building))}
for label, pred, parts in (('published groups', PRED['final model'][:30], P[:30]), ('by building', run('final model', P4), P4)):
    ape = 100 * np.abs(by_repetition(pred, parts) - y) / y
    output['building'][label] = {'mape': ape.mean(), 'affected': ape[:, split].mean(), 'rest': ape[:, ~split].mean()}
print('Same building:', json.dumps(output['building'], default=float), flush=True)

# ---------------------------------------------------------------- 5. interval: one width, or one per price level
R = by_repetition(PRED['final model'], P)
groups, rng = np.unique(G), np.random.default_rng(SEED)
one, by_level = [], []
for _ in range(200):                             # calibrated on half of the groups, checked on the other half
    half = np.isin(G, rng.choice(groups, len(groups) // 2, replace=False))
    p = R[rng.integers(len(R))]
    error, level = np.abs(np.log(y / p)), np.digitize(p, np.quantile(p[half], [.25, .5, .75]))
    q = np.quantile(error[half], 0.8)
    q_level = np.array([np.quantile(error[half & (level == k)], 0.8) for k in range(4)])
    one.append([(error[~half & (level == k)] <= q).mean() for k in range(4)])
    by_level.append([(error[~half & (level == k)] <= q_level[k]).mean() for k in range(4)])
output['interval'] = {'one width': np.mean(one, axis=0).tolist(), 'one per level': np.mean(by_level, axis=0).tolist()}
print('Coverage by quartile of predicted price:', {k: np.round(v, 2).tolist() for k, v in output['interval'].items()}, flush=True)

with open(os.path.join(OUT, 'e31_results.json'), 'w', encoding='utf-8') as fh:
    json.dump(output, fh, indent=1, ensure_ascii=False, default=float)
print('END E31', flush=True)
