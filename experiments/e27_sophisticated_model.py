"""E27: how much does the error drop if everything that helped a little is combined, whatever the complexity?

The main model is XGBoost alone (E26). Here the changes that lowered the MAPE a little in E21–E24 without passing the
0.3 point rule are added one by one, to see whether together they do pass it:
- weights 1/√price in training (E23: −0.26 on XGBoost, −0.36 on LightGBM);
- average of the tuned XGBoost, LightGBM and CatBoost (E22: −0.06);
- Portal C rows of the previous dataset in training (E24).
For each partition (the 100 of E22) the predictions of each model × weights × Portal C are kept, and every combination is
built by averaging log(price). It is evaluated on Portal A only; the Portal C rows that may be a home of
the validation part are removed (src/matching.py).
Training data only; the test set is not opened. Usage: `python experiments/e27_sophisticated_model.py`.
"""
import itertools
import json
import os
import sys

import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
from candidates import Homes, cat, lgbm, one_fold, xgb  # noqa: E402
from evaluation import JOBS, compare, grouped_partitions  # noqa: E402
from evaluation import mape as mape_of  # noqa: E402
from matching import copies, without_copies  # noqa: E402
from paths import DATA, OUT, PREVIOUS_VERSION, TRAIN_FILE, private, saved  # noqa: E402

df = pd.read_csv(DATA / 'processed' / TRAIN_FILE)

E21 = json.load(open(saved('e21_results.json'), encoding='utf-8'))
CFG = E21['data_config']
R = E21['results']
MODELS = {'XGBoost': xgb, 'LightGBM': lgbm, 'CatBoost': cat}
N_A = len(df)
P10 = grouped_partitions(df.group_id.astype(str))

# Portal C rows of the previous dataset, as in E24 (Portal A first: its indices do not change).
previous = pd.read_csv(private('processed', f'train_{PREVIOUS_VERSION}.csv'))
extra_c = previous[previous.source == 'portal_c'].copy()
extra_c['group_id'] = 'previous_' + extra_c.group_id.astype(str)   # its numbers mean nothing in this version
COPIES = copies(extra_c, df)
for c in df.columns:
    if c not in extra_c:
        extra_c[c] = np.nan
homes = Homes(pd.concat([df, extra_c[df.columns]], ignore_index=True))
y, G = homes.y, homes.groups
EXTRA = np.arange(N_A, len(homes.df))


def prediction(i, fam, weighted, with_c):
    tr, te = P10[i]
    if with_c:
        tr = np.concatenate([tr, EXTRA[without_copies(COPIES, G[te])]])
    make_model = lambda: MODELS[fam](**R[f'{fam} · tuned']['params'])  # noqa: E731
    _, lp = one_fold(homes, tr, te, make_model, {**CFG, 'weighted': weighted})
    return (fam, weighted, with_c, i), lp


combos = list(itertools.product(MODELS, (False, True), (False, True)))
print(f'E27 · Portal A {N_A} + Portal C {len(EXTRA)} · {len(P10)} partitions · {len(combos)} models per partition',
      flush=True)
PRED = {}
for fam in MODELS:  # per model, to see progress
    jobs = [(i, fam, p, r) for i in range(len(P10)) for (m, p, r) in combos if m == fam]
    for key, lp in Parallel(n_jobs=JOBS)(delayed(prediction)(*t) for t in jobs):
        PRED[key] = lp
    print(f'  {fam}: done', flush=True)


def mape(members, weighted, with_c):
    return np.array([mape_of(y[te], np.exp(np.mean([PRED[(m, weighted, with_c, i)] for m in members], axis=0)))
                     for i, (_, te) in enumerate(P10)])


LADDER = [
    ('XGBoost alone (main model without the filter, E22)', ['XGBoost'], False, False),
    ('+ weights 1/√price', ['XGBoost'], True, False),
    ('+ average with LightGBM and CatBoost', ['XGBoost', 'LightGBM', 'CatBoost'], True, False),
    ('+ Portal C rows', ['XGBoost', 'LightGBM', 'CatBoost'], True, True),
]
OTHERS = [(f'{"+".join(ms)} · weights {p} · Portal C {r}', list(ms), p, r)
          for k in (1, 2, 3) for ms in itertools.combinations(MODELS, k) for p in (False, True) for r in (False, True)]
base = mape(['XGBoost'], False, False)
output = {'base': base.tolist()}
for heading, items in (('Ladder (each step adds to the previous one)', LADDER), ('All the combinations', OTHERS)):
    print(f'\n{heading}', flush=True)
    for name, ms, p, r in items:
        v = mape(ms, p, r)
        txt = f'{name:<62} MAPE {v.mean():6.2f} %'
        if np.any(v != base):
            c = compare(base, v)
            txt += (f' | Δ {c["difference"]:+5.2f} | improves in {100 * c["improves"]:3.0f} % | Wilcoxon p = {c["wilcoxon"]:.4f}'
                    f' | Nadeau–Bengio p = {c["nadeau_bengio"]:.4f}')
        print(txt, flush=True)
        output[name] = v.tolist()
with open(os.path.join(OUT, 'e27_results.json'), 'w', encoding='utf-8') as fh:
    json.dump(output, fh, indent=1)
print('END E27', flush=True)
