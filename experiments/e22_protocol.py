"""E22: the candidates of E21 measured with 10 × 10 cross-validation.

Run after E21: `python experiments/e22_protocol.py` (with `no_price_m2`: the version without the neighbors' price per
m²). It reads the tuned hyperparameters from `e21_results*.json`; it does not tune again.

Why: E21 explores on 5 × 2 partitions; 10 repetitions of 10 folds with the same seed for everyone give 100 pairs and a
less noisy comparison. It reports MAPE (the main metric) and MAE, RMSE (USD) and R², always on validation: the test set
is not opened. Each candidate is compared with the best one using the paired Wilcoxon test and the corrected t of
Nadeau–Bengio (with 10 folds one trains on 9/10: test/training ratio = 1/9), with Holm.
"""
import json
import os
import sys
import time

import warnings
from functools import partial

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.dummy import DummyRegressor

warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
import candidates  # noqa: E402
from candidates import FAMILIES, Homes, cat, et, hgb, lgbm, mlp, model, net, rf, svr, xgb  # noqa: E402
from evaluation import JOBS, compare, grouped_partitions, holm, metrics  # noqa: E402
from paths import DATA, OUT, TRAIN_FILE, saved  # noqa: E402

NO_PRICE = 'no_price_m2' in sys.argv
homes = Homes(pd.read_csv(DATA / 'processed' / TRAIN_FILE), NO_PRICE)
y, G = homes.y, homes.groups
one_fold = partial(candidates.one_fold, homes)

E21 = json.load(open(saved(f'e21_results{"_no_price_m2" if NO_PRICE else ""}.json'), encoding='utf-8'))
CFG = E21['data_config']
R = E21['results']
BUILDER = {'HGB (control, E20)': hgb, 'Random Forest': rf, 'Extra Trees': et, 'XGBoost': xgb, 'LightGBM': lgbm,
           'CatBoost': cat, 'SVR (RBF)': svr}


def make_tuned(name, p):
    if name.startswith('PyTorch neural network'):
        return lambda: net(layers=tuple([p['width']] * p['layers']), dropout=p['dropout'], lr=p['lr'], wd=p['wd'],
                           loss_name=p['loss_name'])
    if name.startswith('sklearn neural network'):
        return lambda: mlp(hidden_layer_sizes=tuple([p['width']] * p['layers']), alpha=p['alpha'],
                           learning_rate_init=p['learning_rate_init'], activation=p['activation'])
    return lambda: BUILDER[name](**p)


CANDIDATES = {'Baseline: training median': (lambda: model(DummyRegressor(strategy='median')), {}),
              'HGB (control, E20)': (hgb, CFG),
              'Random Forest (default)': (rf, CFG),
              'Ridge degree 2': (FAMILIES['Ridge degree 2'][0], CFG)}
TUNED = []
for n, r in R.items():
    if n.endswith('· tuned'):
        fam = n.replace(' · tuned', '')
        CANDIDATES[n] = (make_tuned(fam, r['params']), CFG)
        TUNED.append(n)
TUNED.sort(key=lambda n: R[n]['mape'])

P10 = grouped_partitions(G)


def errors(te, lp):
    return metrics(y[te], np.exp(lp))


def single_fold(tr, te, make_model, cfg):
    return errors(te, one_fold(tr, te, make_model, cfg)[1])


def average_fold(tr, te, names):
    lp = np.mean([one_fold(tr, te, CANDIDATES[n][0], CANDIDATES[n][1])[1] for n in names], axis=0)
    return errors(te, lp)


TABLE = {}


def run(name, tasks):
    t0 = time.time()
    res = Parallel(n_jobs=JOBS)(tasks)
    TABLE[name] = {k: [r[k] for r in res] for k in res[0]}
    m = {k: np.mean(v) for k, v in TABLE[name].items()}
    print(f'{name:<58} MAPE {m["mape"]:6.2f} % | MAE USD {m["mae"]:>9,.0f} | RMSE USD {m["rmse"]:>9,.0f} | '
          f'R² {m["r2"]:.3f} | {round(time.time() - t0)} s', flush=True)


print(('WITHOUT' if NO_PRICE else 'WITH') + f' the neighbors’ price per m² · E22 · {len(homes.df)} properties · 10 × 10 = '
      f'{len(P10)} partitions · data configuration {CFG or "of the control"}', flush=True)
for name, (make_model, cfg) in CANDIDATES.items():
    run(name, (delayed(single_fold)(tr, te, make_model, cfg) for tr, te in P10))
for k in (2, 3):
    if len(TUNED) >= k:
        run(f'Mean of the {k} best tuned', (delayed(average_fold)(tr, te, TUNED[:k]) for tr, te in P10))

print('\nComparison with the best (MAPE per partition, 100 pairs)', flush=True)
best = min(TABLE, key=lambda n: np.mean(TABLE[n]['mape']))
others = [n for n in TABLE if n != best]
rows = [compare(TABLE[best]['mape'], TABLE[n]['mape']) for n in others]
print(f'Best: {best}', flush=True)
for n, r, adjusted in zip(others, rows, holm([r['nadeau_bengio'] for r in rows])):
    print(f'  {n:<56} +{r["difference"]:5.2f} MAPE pts | the best wins in {100 * (1 - r["improves"]):3.0f} % | '
          f'Wilcoxon p = {r["wilcoxon"]:.4f} | Nadeau–Bengio p = {r["nadeau_bengio"]:.4f} (Holm {adjusted:.4f})', flush=True)

with open(os.path.join(OUT, f'e22_results{"_no_price_m2" if NO_PRICE else ""}.json'), 'w', encoding='utf-8') as fh:
    json.dump({'data_config': CFG, 'best': best, 'per_partition': TABLE}, fh, indent=1, default=float)
