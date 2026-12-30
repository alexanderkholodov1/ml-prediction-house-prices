"""E29 · Sophisticated model: location without prices (municipal land registry and OpenStreetMap), ensemble, weights and
more data, with a stratified holdout.

Design (docs/experiments.md):
1. **Stratified split, fixed beforehand.** The test set has more expensive houses than the training
   set (section 9 of the report) and is not used here. Before seeing any result, a 20 % holdout is set aside from training with StratifiedGroupKFold: by group (a
   project is never split) and stratified by type × price quintile, so the holdout resembles the rest. The list of
   groups is saved; the holdout is evaluated at the end, with both models.
2. **Everything that is decided is decided on the 80 % development split**, with 5 × 10 partitions stratified by group.
3. **Paired comparison** against the conservative model on the same partitions (Wilcoxon and Nadeau–Bengio).
4. **Selection rule declared beforehand:** the sophisticated model is the variant with the lowest mean development MAPE;
   hyperparameters are not tuned again (the winner's curse of E25: with 1 400 homes, choosing among many nearly equal
   ones overfits the choice).
5. **No leakage:** the new variables use no price at all (src/location.py); the Portal C rows that may be a home of
   the validation part or the holdout are removed (src/matching.py).

Variants (all with the hyperparameters of E21):
  conservative           the final model: neighbors + 70 % filter + XGBoost
  no neighbors           without the neighbors' price per m² (E22 without neighbors gave 17.40 % against 17.49 %)
  + land value           land value from the registry (USD/m²) and log(land value × area)
  + OSM                  distances to roads, shops, schools, universities, health care and parks
  + coordinates          latitude and longitude as predictors
  + location             land value + OSM + coordinates, with and without neighbors
  + weights / XGB+LGBM / Portal C, on top of the full location
Usage: `python experiments/e29_sophisticated.py`.
"""
import json
import os
import sys
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.feature_selection import SelectPercentile, f_regression
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder

warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
import model  # noqa: E402
from evaluation import JOBS, compare, metrics  # noqa: E402
from location import load_external, location_features  # noqa: E402
from matching import copies, without_copies  # noqa: E402
from neighbors import NeighborsPriceM2  # noqa: E402
from paths import CATEGORY_ORDER, DATA, OUT, PREVIOUS_VERSION, TRAIN_FILE, private, saved  # noqa: E402

SEED = 42
E21 = json.load(open(saved('e21_results.json'), encoding='utf-8'))['results']
XGB = {**dict(objective='reg:absoluteerror'), **E21['XGBoost · tuned']['params'], 'n_jobs': 1, 'random_state': SEED}
LGBM = {**dict(subsample_freq=1, verbose=-1), **E21['LightGBM · tuned']['params'], 'n_jobs': 1, 'random_state': SEED}

# ---------------------------------------------------------------- data: Portal A + Portal C + location features
df = pd.read_csv(DATA / 'processed' / TRAIN_FILE)
N = len(df)
previous = pd.read_csv(private('processed', f'train_{PREVIOUS_VERSION}.csv'))
extra_c = previous[previous.source == 'portal_c'].copy()
extra_c['group_id'] = 'previous_' + extra_c.group_id.astype(str)   # its numbers mean nothing in this version
COPIES = copies(extra_c, df)
for c in df.columns:
    if c not in extra_c:
        extra_c[c] = np.nan
everything = pd.concat([df, extra_c[df.columns]], ignore_index=True)
zones, osm = load_external(private('raw', 'external', 'land_value_zones.geojson'),
                          private('raw', 'external', 'osm_valleys.json'))
U = location_features(everything.latitude, everything.longitude, zones, osm).drop(columns='land_zone_name')
U['log_land_value'] = np.log(U.land_value_m2 * everything.area_m2)
LAND_VALUE = ['land_value_m2', 'log_land_value']
OSM = [c for c in U.columns if c.startswith(('km_', 'n_'))]
COORD = ['latitude', 'longitude']
X = pd.concat([model.prepare(everything), U], axis=1)
y = everything.price_usd.to_numpy(float)
G = X.group_id.to_numpy()
EXTRA = np.arange(N, len(everything))
print(f'Portal A {N} · Portal C {len(EXTRA)} · with land value {U.land_value_m2[:N].notna().sum()} of {N}', flush=True)

# ---------------------------------------------------------------- 1. stratified holdout, fixed before anything else
q = pd.qcut(np.log(y[:N]), 5, labels=False)
# The type goes as a number: the split depends on the order of the labels, and must not change with their names.
stratum = df.property_type.map(CATEGORY_ORDER[1].index).astype(str).to_numpy() + '_' + q.astype(str)
_, holdout = next(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=2026).split(np.zeros(N), stratum, G[:N]))
development = np.setdiff1d(np.arange(N), holdout)
holdout_groups = sorted(set(G[holdout]))
OUT.mkdir(parents=True, exist_ok=True)
with open(os.path.join(OUT, 'e29_holdout_groups.json'), 'w', encoding='utf-8') as fh:
    json.dump(holdout_groups, fh)


def composition(idx):
    t = df.iloc[idx]
    return (f'{len(idx)} homes · houses {100 * (t.property_type == "house").mean():.0f} % · project units '
            f'{100 * t.is_project_unit.astype(float).mean():.0f} % · median USD {t.price_usd.median():,.0f}')


print('Development:', composition(development), '\nHoldout:    ', composition(holdout), flush=True)

P = [(development[a], development[b]) for r in range(5) for a, b in
     StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=SEED + r).split(
         np.zeros(len(development)), stratum[development], G[development])]


# ---------------------------------------------------------------- 2. variants
def build(fam='xgb', neighbors=True, extra=(), percentile=100):
    from lightgbm import LGBMRegressor
    from xgboost import XGBRegressor
    num = model.NUMERIC + model.KEYWORDS + (['neighbors_price_m2'] if neighbors else []) + list(extra)
    pre = ColumnTransformer([
        ('areas', Pipeline([('log', FunctionTransformer(np.log1p, feature_names_out='one-to-one')),
                            ('imp', SimpleImputer(strategy='median', add_indicator=True))]), model.AREAS),
        ('num', SimpleImputer(strategy='median', add_indicator=True), num),
        ('cat', OneHotEncoder(categories=CATEGORY_ORDER, handle_unknown='ignore', min_frequency=5, sparse_output=False), model.CATEGORICAL)])
    est = XGBRegressor(**XGB) if fam == 'xgb' else LGBMRegressor(**LGBM)
    steps = ([('neighbors', NeighborsPriceM2(k=10))] if neighbors else []) + [
        ('pre', pre), ('filter', SelectPercentile(f_regression, percentile=percentile)), ('model', est)]
    return TransformedTargetRegressor(regressor=Pipeline(steps), func=np.log, inverse_func=np.exp, check_inverse=False)


LOCATION = LAND_VALUE + OSM + COORD
VARIANTS = {
    'conservative (final)': dict(percentile=70),
    'conservative without filter': dict(),
    'no neighbors': dict(neighbors=False),
    '+ land value': dict(extra=LAND_VALUE),
    '+ OSM': dict(extra=OSM),
    '+ coordinates': dict(extra=COORD),
    '+ location (land value+OSM+coord.)': dict(extra=LOCATION),
    '+ location, no neighbors': dict(extra=LOCATION, neighbors=False),
    '+ location + weights 1/√price': dict(extra=LOCATION, weighted=True),
    '+ location · XGB+LGBM': dict(extra=LOCATION, families=('xgb', 'lgbm')),
    '+ location + Portal C': dict(extra=LOCATION, extra_c=True),
    '+ location · XGB+LGBM + weights + Portal C': dict(extra=LOCATION, families=('xgb', 'lgbm'), weighted=True, extra_c=True),
    '+ location no neighbors · XGB+LGBM + weights + Portal C': dict(extra=LOCATION, neighbors=False, families=('xgb', 'lgbm'),
                                                                    weighted=True, extra_c=True),
}


def fit_predict(tr, te, cfg):
    """Predicted log(price) on `te`: mean in log over the families of the variant."""
    cfg = dict(cfg)
    families = cfg.pop('families', ('xgb',))
    weighted, with_c = cfg.pop('weighted', False), cfg.pop('extra_c', False)
    if with_c:
        tr = np.concatenate([tr, EXTRA[without_copies(COPIES, np.concatenate([G[te], G[holdout]]))]])
    kw = {}
    if weighted:
        w = 1 / np.sqrt(y[tr])
        kw['model__sample_weight'] = w / w.mean()
    lp = [np.log(build(f, **cfg).fit(X.iloc[tr], y[tr], **kw).predict(X.iloc[te])) for f in families]
    return np.mean(lp, axis=0)


def mape_of(lp, te):
    return 100 * np.mean(np.abs(np.exp(lp) - y[te]) / y[te])


print(f'\n{len(P)} development partitions (5 × 10, stratified by group) · {len(VARIANTS)} variants', flush=True)
M = {}
for v, cfg in VARIANTS.items():
    M[v] = np.array(Parallel(n_jobs=JOBS)(delayed(lambda tr, te: mape_of(fit_predict(tr, te, cfg), te))(tr, te)
                                        for tr, te in P))
    print(f'  {v:<52} MAPE {M[v].mean():6.2f} %', flush=True)

base = M['conservative (final)']
print('\nAgainst the conservative one (same 50 partitions):', flush=True)
table = {}
for v, m in M.items():
    row = dict(mape=m.mean())
    if np.any(m != base):
        c = compare(base, m)
        row |= dict(delta=c['difference'], improved=c['improves'], wilcoxon=c['wilcoxon'], nadeau_bengio=c['nadeau_bengio'])
        print(f'  {v:<52} {m.mean():6.2f} % | Δ {row["delta"]:+5.2f} | improves in {100 * row["improved"]:3.0f} % | '
              f'Wilcoxon p = {row["wilcoxon"]:.4f} | Nadeau–Bengio p = {row["nadeau_bengio"]:.4f}', flush=True)
    table[v] = row

# ---------------------------------------------------------------- 3. the holdout
chosen = min(M, key=lambda v: M[v].mean())
print(f'\nSophisticated (lowest development MAPE): {chosen}', flush=True)
final = {}
for v in dict.fromkeys(['conservative (final)', chosen]):
    lp = fit_predict(development, holdout, VARIANTS[v])
    final[v] = {**metrics(y[holdout], np.exp(lp)), 'pred': np.exp(lp).tolist()}
    print(f'  HOLDOUT · {v:<44} MAPE {final[v]["mape"]:.2f} % | MAE USD {final[v]["mae"]:,.0f} | '
          f'RMSE USD {final[v]["rmse"]:,.0f} | R² {final[v]["r2"]:.3f}', flush=True)
if chosen != 'conservative (final)':
    # Interval of the difference by group bootstrap (projects are resampled whole).
    ec = np.abs(np.array(final['conservative (final)']['pred']) - y[holdout]) / y[holdout]
    es = np.abs(np.array(final[chosen]['pred']) - y[holdout]) / y[holdout]
    gr = pd.Series(G[holdout])
    codes, uniques = pd.factorize(gr)
    rng = np.random.default_rng(SEED)
    diffs = []
    for _ in range(2000):
        chosen_ids = rng.integers(0, len(uniques), len(uniques))
        rows = np.concatenate([np.flatnonzero(codes == k) for k in chosen_ids])
        diffs.append(100 * (es[rows].mean() - ec[rows].mean()))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    print(f'  Difference on the holdout (sophisticated − conservative): {100 * (es.mean() - ec.mean()):+.2f} points, '
          f'95 % CI by group bootstrap [{lo:+.2f}, {hi:+.2f}]', flush=True)
    final['difference_ci95'] = [lo, hi]

OUT.mkdir(parents=True, exist_ok=True)
with open(os.path.join(OUT, 'e29_results.json'), 'w', encoding='utf-8') as fh:
    json.dump({'development': {v: m.tolist() for v, m in M.items()}, 'table': table, 'chosen': chosen,
               'holdout': {k: (v if k == 'difference_ci95' else {kk: vv for kk, vv in v.items() if kk != 'pred'})
                           for k, v in final.items()}}, fh, indent=1, default=float)
print('END E29', flush=True)
