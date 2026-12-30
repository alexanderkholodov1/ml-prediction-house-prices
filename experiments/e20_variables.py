"""E20: is the Portal A only dataset adopted, and which new variables get in?

Reads only the training sets; the test set is not opened. Method (docs/experiments.md, "How it is measured"): HGB with
absolute loss on log(price), the 7 control variables of E19, GroupKFold 5 × 2 by `group_id` (SEED 42). A group of
variables gets in if it lowers the MAPE by 0.3 points or more.

Part 1. Dataset: the MAPE of two different datasets cannot be compared directly (the properties change). Out-of-fold
predictions are computed on the old dataset (2026-12-06, three portals) and the new one (2026-12-10) with the same model, and the error is
compared only on the homes present in both, recognized by their listings (src/matching.py).
Part 2. Variables: each new group is added alone to the control; at the end, those that passed the rule go together.
The neighbors go alone, without latitude and longitude as predictors, and without the group of the home, as in the final
model. Everything learned from data (imputation, neighbors' price per m², TF-IDF + SVD) is fitted inside each fold.
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.neighbors import BallTree
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
from evaluation import JOBS, corrected_t, grouped_partitions  # noqa: E402
from matching import shared_listings  # noqa: E402
from paths import CATEGORY_ORDER, DATA, OUT, PREVIOUS_VERSION, TRAIN_FILE, private  # noqa: E402

SEED = 42
NEW = pd.read_csv(DATA / 'processed' / TRAIN_FILE)
OLD = pd.read_csv(private('processed', f'train_{PREVIOUS_VERSION}.csv'))

BASE = ['area_m2', 'area_covered_m2', 'bathrooms', 'age_years', 'is_project_unit']
CAT = ['sector', 'property_type']
LOG = ['area_m2', 'area_covered_m2', 'area_land_m2', 'area_garden_m2', 'hoa_fee_usd']
GROUPS = {
    'bedrooms and parking': ['bedrooms', 'parking_spaces'],
    'coordinates': ['latitude', 'longitude'],
    'price/m² of 10 neighbors': ['__neighbors'],
    'areas in the description (land, garden, floors)': ['area_land_m2', 'area_garden_m2', 'n_floors'],
    'description keywords': [c for c in NEW if c.startswith('desc_') and c != 'desc_length'],
    'listing signals (photos, length, days, HOA fee)': ['n_photos', 'desc_length', 'n_features', 'days_listed',
                                                        'hoa_fee_usd'],
    'full text (TF-IDF + SVD 50)': ['__text'],
}


def folds(df):
    return grouped_partitions(df.group_id, 5, (SEED, SEED + 1))


class TextSVD(BaseEstimator, TransformerMixin):
    """TF-IDF (words and pairs) + SVD to 50 dimensions; fitted only on the training part of the fold."""
    def fit(self, X, y=None):
        t = X.iloc[:, 0].fillna('')
        self.tf_ = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=20000, sublinear_tf=True).fit(t)
        self.svd_ = TruncatedSVD(n_components=50, random_state=SEED).fit(self.tf_.transform(t))
        return self

    def transform(self, X):
        return self.svd_.transform(self.tf_.transform(X.iloc[:, 0].fillna('')))


def neighbors(df, tr, te, y, k=10):
    """Median log(price/m²) of the k geographic neighbors in the training part of the fold, without the group of the home."""
    out = np.full(len(df), np.nan)
    ref, group = df.area_covered_m2.fillna(df.area_m2).to_numpy(), df.group_id.to_numpy()
    has_coord = df.latitude.notna().to_numpy()
    coords = np.radians(df[['latitude', 'longitude']].to_numpy())
    base = tr[has_coord[tr] & ~np.isnan(ref[tr])]
    tree = BallTree(coords[base], metric='haversine')
    ppm = np.log(y[base] / ref[base])
    for idx in (tr, te):
        for row, near in zip(ok := idx[has_coord[idx]], tree.query(coords[ok], k=k + 8)[1] if len(ok) else []):
            valid = [v for v in near if group[base[v]] != group[row]][:k]
            out[row] = np.median(ppm[valid]) if valid else np.nan
    return out


def oof(df, extra=(), partitions=None):
    """Out-of-fold prediction (mean of the 2 repetitions) and MAPE of each of the 10 partitions."""
    extra = list(extra)
    text, vec = '__text' in extra, '__neighbors' in extra
    num = BASE + [c for c in extra if not c.startswith('__')]
    num = list(dict.fromkeys(num))
    X = df[num + CAT].astype({c: float for c in num}).copy()
    for c in num:
        if c in LOG:
            X[c] = np.log1p(X[c])
    if text:
        X['clean_description'] = df['clean_description']
    y = df.price_usd.to_numpy()
    parts = [('num', SimpleImputer(strategy='median', add_indicator=True), num + (['vec'] if vec else [])),
             ('cat', Pipeline([('imp', SimpleImputer(strategy='constant', fill_value='x')),
                               ('ohe', OneHotEncoder(categories=CATEGORY_ORDER, handle_unknown='ignore', min_frequency=5, sparse_output=False))]), CAT)]
    if text:
        parts.append(('txt', TextSVD(), ['clean_description']))
    model = Pipeline([('pre', ColumnTransformer(parts)),
                      ('m', HistGradientBoostingRegressor(loss='absolute_error', learning_rate=0.05, max_iter=500,
                                                          min_samples_leaf=10, random_state=SEED))])

    def one(tr, te):
        Xf = X.copy()
        if vec:
            Xf['vec'] = neighbors(df, tr, te, y)
        m = clone(model).fit(Xf.iloc[tr], np.log(y[tr]))
        return m.predict(Xf.iloc[te])

    parts = partitions or folds(df)
    s, n, per_fold = np.zeros(len(y)), np.zeros(len(y)), []
    for (_, te), lp in zip(parts, Parallel(n_jobs=JOBS)(delayed(one)(tr, te) for tr, te in parts)):
        s[te] += lp
        n[te] += 1
        per_fold.append(np.mean(np.abs(np.exp(lp) - y[te]) / y[te]))
    return np.exp(s / n), np.array(per_fold)


RESULT = {'variables': {}}


def report_line(name, p, y, pf=None, pf_ctrl=None):
    ape = np.abs(p - y) / y
    txt = f'{name:<52} MAPE {100 * ape.mean():6.2f} % | median {100 * np.median(ape):5.2f} % | ≤10 % {100 * (ape <= .1).mean():4.1f} %'
    if pf is not None and pf_ctrl is not None:
        d = 100 * (pf - pf_ctrl)
        p_value = corrected_t(d, folds=5)[1]
        txt += f' | Δ {d.mean():+5.2f} pts, best in {(d < 0).sum()}/10 partitions, Nadeau–Bengio p = {p_value:.2f}'
        RESULT['variables'][name.removeprefix('+ ')] = {'per_partition': (100 * pf).tolist(), 'difference': d.mean(),
                                                        'nadeau_bengio_p': p_value}
    print(txt, flush=True)
    return 100 * ape.mean()


# ---------------- Part 1: NEW or OLD? ----------------
print(f'OLD (2026-12-06): {len(OLD)} properties {OLD.source.value_counts().to_dict()} | NEW (2026-12-10): {len(NEW)} properties')
p3, _ = oof(OLD)
p7, _ = oof(NEW)
pairs = np.array(shared_listings(OLD, NEW))
i, j = pairs[:, 0], pairs[:, 1]
y3, y7 = OLD.price_usd.to_numpy(), NEW.price_usd.to_numpy()
e3, e7 = 100 * np.abs(p3 - y3)[i] / y3[i], 100 * np.abs(p7 - y7)[j] / y7[j]
g = NEW.group_id.to_numpy()[j]
rows, rng = pd.Series(np.arange(len(g))).groupby(g).apply(np.array).tolist(), np.random.default_rng(SEED)
gains = [(e3 - e7)[np.concatenate([rows[k] for k in rng.integers(0, len(rows), len(rows))])].mean() for _ in range(2000)]
low, high = np.percentile(gains, [2.5, 97.5])
print('\nPart 1 · same control model (7 variables), each one on its dataset')
report_line('OLD, all its properties', p3, y3)
report_line('NEW, all its properties', p7, y7)
print(f'In the {len(pairs)} homes present in both: MAPE OLD {e3.mean():.2f} % | NEW {e7.mean():.2f} % | improvement '
      f'{(e3 - e7).mean():.2f} points, 95 % CI by group bootstrap [{low:.2f}, {high:.2f}]')
RESULT['dataset'] = {'homes_in_both': len(pairs), 'old': e3.mean(), 'new': e7.mean(), 'improvement_ci95': [low, high]}
if len(sys.argv) > 1 and sys.argv[1] == 'dataset_only':
    raise SystemExit

# ---------------- Part 2: new variables on NEW ----------------
F = folds(NEW)
y = NEW.price_usd.to_numpy()
print(f'\nPart 2 · NEW, {len(NEW)} properties, 10 grouped partitions; rule: lower it by 0.3 points')
pc, fc = oof(NEW, (), F)
ctrl = report_line('control: 7 variables', pc, y)
passing = []
for name, cols in GROUPS.items():
    p, f = oof(NEW, cols, F)
    m = report_line(f'+ {name}', p, y, f, fc)
    if ctrl - m >= 0.3:
        passing.append(name)
print('\nPass the rule:', passing or 'none')
if len(passing) > 1:
    joined = [c for n in passing for c in GROUPS[n]]
    p, f = oof(NEW, joined, F)
    report_line('+ all that pass, together', p, y, f, fc)
# What the final model uses (docs/experiments.md, E20).
ADOPTED = ['bedrooms and parking', 'price/m² of 10 neighbors', 'description keywords']
p, f = oof(NEW, [c for n in ADOPTED for c in GROUPS[n]], F)
report_line('+ the three of the final model', p, y, f, fc)
RESULT['control'] = (100 * fc).tolist()
RESULT['pass_the_rule'] = passing
with open(os.path.join(OUT, 'e20_results.json'), 'w', encoding='utf-8') as fh:
    json.dump(RESULT, fh, indent=1, ensure_ascii=False, default=float)
print('END E20', flush=True)
