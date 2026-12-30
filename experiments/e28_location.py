"""E28 (sophisticated model): is location information missing? Hypothesis: the model "averages" Cumbayá, Tumbaco and
Puembo, which differ a lot from each other and inside.

On the final model (XGBoost of E26, 70 % filter) and the 100 partitions of E22 it measures:
1. Moran's I of the out-of-fold errors (first repetition): if the errors of nearby homes look alike, the model is
   missing location.
2. Variants, paired against the final model:
   a. + neighborhood from the address: the raw address (`street_address`) is split into words and word pairs; for each
      home the most specific name that appears in at least 5 training groups is taken, and the variable is the median
      log(price/m²) of those homes, without the home itself or its group (as with the neighbors).
   b. + latitude and longitude as predictors.
   c. a + b.
   d. one model per sector (Cumbayá, Tumbaco, Puembo), each trained only on its sector.
Training data only; the test set is not opened. Usage: `python experiments/e28_location.py`.
"""
import json
import os
import re
import sys
import unicodedata
import warnings
from collections import defaultdict

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.feature_selection import SelectPercentile, f_regression
from sklearn.impute import SimpleImputer
from sklearn.neighbors import BallTree
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder
from xgboost import XGBRegressor

warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
import model  # noqa: E402
from evaluation import JOBS, compare, grouped_partitions  # noqa: E402
from neighbors import NeighborsPriceM2  # noqa: E402
from paths import CATEGORY_ORDER, DATA, OUT, TRAIN_FILE, saved  # noqa: E402

SEED = 42
df = pd.read_csv(DATA / 'processed' / TRAIN_FILE)

# ---------------------------------------------------------------- address of each home (raw Portal A data)
raw = []
for f in (DATA / 'raw' / 'portal_a').glob('portal_a*.csv'):
    t = pd.read_csv(f, low_memory=False)
    if {'listing_id', 'street_address'} <= set(t.columns):
        raw.append(t[['listing_id', 'street_address']])
addresses = pd.concat(raw).dropna().astype(str).drop_duplicates('listing_id').set_index('listing_id').street_address
ids = df.listing_ids.astype(str).str.split('|').explode().str.replace('portal_a:', '', regex=False)
df['address'] = ids.map(addresses).groupby(level=0).first()
GENERIC = set('''de del la las los el y en a al con por para se vende venta vendo casa casas departamento departamentos
suite dormitorios dormitorio habitaciones calle calles avenida av via sector cumbaya tumbaco puembo quito pichincha
ecuador ubicada ubicado ubicacion dentro urbanizacion conjunto privado estrenar lote oe nro numero esquina junto cerca
frente lado entre barrio zona parroquia norte sur este oeste'''.split())


def names(text):
    """Words (≥ 4 letters) and word pairs of the address, without generic words or the sector."""
    if not isinstance(text, str):
        return []
    t = unicodedata.normalize('NFKD', text.lower()).encode('ascii', 'ignore').decode()
    w = [x for x in re.sub(r'[^a-z ]', ' ', t).split() if len(x) >= 3 and x not in GENERIC]
    return sorted(set([x for x in w if len(x) >= 4] + [f'{a} {b}' for a, b in zip(w, w[1:])]))


df['address_names'] = df['address'].map(names)
print(f'With address: {df.address.notna().sum()} of {len(df)}', flush=True)


class NeighborhoodPriceM2(BaseEstimator, TransformerMixin):
    """Median log(price/m²) of the training homes that share the most specific name of the address
    (present in ≥ `minimum` groups). When training it leaves out the home itself and its group."""

    def __init__(self, minimum=5):
        self.minimum = minimum

    def fit(self, X, y):
        area = X['area_covered_m2'].fillna(X['area_m2']).to_numpy(float)
        ppm = np.asarray(y, float) - np.log(area)
        self.by_name_ = defaultdict(list)
        for n, g, v in zip(X['address_names'], X['group_id'], ppm):
            if np.isfinite(v):
                for k in n:
                    self.by_name_[k].append((g, v))
        return self

    def _values(self, X, exclude):
        out = np.full(len(X), np.nan)
        for i, (n, g) in enumerate(zip(X['address_names'], X['group_id'])):
            best = None
            for k in n:
                rows = [(gg, v) for gg, v in self.by_name_.get(k, []) if not (exclude and gg == g)]
                if len({gg for gg, _ in rows}) >= self.minimum and (best is None or len(rows) < len(best)):
                    best = rows
            if best:
                out[i] = np.median([v for _, v in best])
        return X.drop(columns=['address_names']).assign(neighborhood_price_m2=out)

    def transform(self, X):
        return self._values(X, exclude=False)

    def fit_transform(self, X, y=None, **kw):
        return self.fit(X, y)._values(X, exclude=True)


E21 = json.load(open(saved('e21_results.json'), encoding='utf-8'))
XGB = {**E21['results']['XGBoost · tuned']['params'], 'n_jobs': 1, 'random_state': SEED}


def build(neighborhood=False, coordinates=False):
    num = model.NUMERIC + model.KEYWORDS + ['neighbors_price_m2'] + (['neighborhood_price_m2'] if neighborhood else [])
    columns = [('areas', Pipeline([('log', FunctionTransformer(np.log1p, feature_names_out='one-to-one')),
                                   ('imp', SimpleImputer(strategy='median', add_indicator=True))]), model.AREAS),
               ('num', SimpleImputer(strategy='median', add_indicator=True), num),
               ('cat', OneHotEncoder(categories=CATEGORY_ORDER, handle_unknown='ignore', min_frequency=5, sparse_output=False), model.CATEGORICAL)]
    if coordinates:
        columns.append(('coord', SimpleImputer(strategy='median', add_indicator=True), ['latitude', 'longitude']))
    # The neighborhood goes before the neighbors: it needs `group_id`, which NeighborsPriceM2 removes.
    steps = [('neighborhood', NeighborhoodPriceM2())] if neighborhood else [('no_neighborhood', FunctionTransformer(
        lambda X: X.drop(columns=['address_names'])))]
    steps += [('neighbors', NeighborsPriceM2(k=10)), ('pre', ColumnTransformer(columns)), ('filter', SelectPercentile(f_regression, percentile=70)),
              ('model', XGBRegressor(**XGB))]
    return TransformedTargetRegressor(regressor=Pipeline(steps), func=np.log, inverse_func=np.exp, check_inverse=False)


X = model.prepare(df).assign(address_names=df['address_names'])
y = df.price_usd.to_numpy(float)
G = X.group_id.to_numpy()
SECTOR = df.sector.to_numpy()
P10 = grouped_partitions(G)


def prediction(i, variant):
    tr, te = P10[i]
    if variant == 'by sector':
        p = np.empty(len(te))
        for s in np.unique(SECTOR):
            a, b = tr[SECTOR[tr] == s], te[SECTOR[te] == s]
            if len(b):
                p[SECTOR[te] == s] = clone(build()).fit(X.iloc[a], y[a]).predict(X.iloc[b])
        return p
    neighborhood, coord = {'control': (False, False), '+ neighborhood from the address': (True, False),
                           '+ latitude and longitude': (False, True), '+ neighborhood and coordinates': (True, True)}[variant]
    return clone(build(neighborhood, coord)).fit(X.iloc[tr], y[tr]).predict(X.iloc[te])


VARIANTS = ['control', '+ neighborhood from the address', '+ latitude and longitude', '+ neighborhood and coordinates', 'by sector']
PRED = {v: Parallel(n_jobs=JOBS)(delayed(prediction)(i, v) for i in range(len(P10))) for v in VARIANTS}


def mape(v):
    return np.array([100 * np.mean(np.abs(p - y[te]) / y[te]) for p, (_, te) in zip(PRED[v], P10)])


# ---------------------------------------------------------------- 1. Moran's I of the errors (first repetition)
out_of_fold = np.full(len(y), np.nan)
for p, (_, te) in zip(PRED['control'][:10], P10[:10]):
    out_of_fold[te] = p
error = np.log(y / out_of_fold)
coord = X[['latitude', 'longitude']].to_numpy(float)
ok = ~np.isnan(coord[:, 0])
e, c = error[ok] - error[ok].mean(), np.radians(coord[ok])
_, vec = BallTree(c, metric='haversine').query(c, k=11)
vec = vec[:, 1:]


def moran(e):
    return len(e) * np.sum(e[:, None] * e[vec]) / (vec.size * np.sum(e ** 2))


I = moran(e)
rng = np.random.default_rng(SEED)
null_values = np.array([moran(rng.permutation(e)) for _ in range(999)])
p_moran = (1 + np.sum(null_values >= I)) / 1000
print(f"Moran’s I of the errors (10 neighbors, {ok.sum()} homes with coordinates): I = {I:.3f}, p = {p_moran:.3f}",
      flush=True)
for s in np.unique(SECTOR):
    m = SECTOR == s
    print(f'  control error in {s:<8}: MAPE {100 * np.mean(np.abs(out_of_fold[m] - y[m]) / y[m]):.1f} % | '
          f'mean log bias {np.mean(error[m]):+.3f} | {m.sum()} homes', flush=True)

# ---------------------------------------------------------------- 2. variants
base = mape('control')
output = {'moran_I': I, 'moran_p': p_moran, 'control': base.tolist()}
print(f'\n{"control (final model, E26)":<34} MAPE {base.mean():.2f} %', flush=True)
for v in VARIANTS[1:]:
    m = mape(v)
    c = compare(base, m)
    print(f'{v:<34} MAPE {m.mean():.2f} % | Δ {c["difference"]:+.2f} | improves in {100 * c["improves"]:3.0f} % | '
          f'Wilcoxon p = {c["wilcoxon"]:.4f} | Nadeau–Bengio p = {c["nadeau_bengio"]:.4f}',
          flush=True)
    output[v] = m.tolist()
OUT.mkdir(parents=True, exist_ok=True)
with open(os.path.join(OUT, 'e28_results.json'), 'w', encoding='utf-8') as fh:
    json.dump(output, fh, indent=1, default=float)
print('END E28', flush=True)
