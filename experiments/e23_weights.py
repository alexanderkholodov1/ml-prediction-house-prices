"""E23: does giving more weight to cheap homes improve the tuned models? (10 × 10)

In E21 (section 2), weighting each home by 1/√price in training lowered the MAPE of the control HGB by 0.42 points (8 of
10 partitions), but the script did not carry that change to the tuned models. Here it is tried on the two best tuned
models of E21, with and without weights, on the same 100 partitions of E22, compared with the paired Wilcoxon test and
Nadeau–Bengio.

Why it might help: MAPE measures relative error, so an error of USD 20 000 weighs much more on a USD 100 000 home than
on a USD 1 000 000 one. Training on log(price) already brings the loss closer to the relative error; the 1/√price weight
pushes a little further towards cheap homes. It is measured, not assumed.

Usage: `python experiments/e23_weights.py` (with `no_price_m2`: the version without the neighbors' price per m²).
Training data only; the test set is not opened.
"""
import json
import os
import sys

import warnings
from functools import partial

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
import candidates  # noqa: E402
from candidates import Homes, cat, et, hgb, lgbm, rf, svr, xgb  # noqa: E402
from evaluation import JOBS, compare, grouped_partitions, mape  # noqa: E402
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
tuned = sorted([n for n in R if n.endswith('· tuned') and n.replace(' · tuned', '') in BUILDER],
               key=lambda n: R[n]['mape'])[:2]
P10 = grouped_partitions(G)


def mape_fold(tr, te, make_model, cfg):
    _, lp = one_fold(tr, te, make_model, cfg)
    return mape(y[te], np.exp(lp))


print(('WITHOUT' if NO_PRICE else 'WITH') + f' the neighbors’ price per m² · E23 · {len(P10)} partitions · '
      f'models: {tuned}', flush=True)
output = {}
for n in tuned:
    fam = n.replace(' · tuned', '')
    make_model = (lambda f=fam, p=R[n]['params']: BUILDER[f](**p))
    without = np.array(Parallel(n_jobs=JOBS)(delayed(mape_fold)(tr, te, make_model, CFG) for tr, te in P10))
    with_ = np.array(Parallel(n_jobs=JOBS)(delayed(mape_fold)(tr, te, make_model, {**CFG, 'weighted': True}) for tr, te in P10))
    r = compare(without, with_)
    print(f'{n:<26} no weights {without.mean():6.2f} % | with weights 1/√price {with_.mean():6.2f} % | Δ {r["difference"]:+5.2f} pts | '
          f'improves in {100 * r["improves"]:3.0f} % of the partitions | Wilcoxon p = {r["wilcoxon"]:.4f} | Nadeau–Bengio p = {r["nadeau_bengio"]:.4f}',
          flush=True)
    output[n] = {'unweighted': without.tolist(), 'weighted': with_.tolist(), 'wilcoxon': r['wilcoxon'], 'nadeau_bengio': r['nadeau_bengio']}
with open(os.path.join(OUT, f'e23_results{"_no_price_m2" if NO_PRICE else ""}.json'), 'w', encoding='utf-8') as fh:
    json.dump(output, fh, indent=1, default=float)
