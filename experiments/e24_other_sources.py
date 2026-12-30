"""E24: does the model improve if Portals B and C are added to the training data?

Same tuned XGBoost of E21 (with the neighbors' price per m²) and same 100 partitions of E22. In each partition it trains
on the Portal A homes of the fold plus the Portal B and C homes of the previous training set (`train_2026-12-06.csv`),
and it is evaluated only on the Portal A validation homes: that way the MAPE is compared pair by pair with E22.
- A row from another source that may be the same home as one of the validation part is removed from that fold
  (src/matching.py: a shared listing, or the same features with price within 2 % and area within 5 %).
- The test set is not touched: the split of version 2026-12-10 kept that of 2026-12-06, so the training rows of
  2026-12-06 are never test rows.
- The other sources lack the columns only Portal A has (full description, keywords): they stay NaN.

Usage: `python experiments/e24_other_sources.py`.
"""
import json
import os
import sys

import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
from candidates import Homes, one_fold, xgb  # noqa: E402
from evaluation import JOBS, compare, grouped_partitions, mape  # noqa: E402
from matching import copies, without_copies  # noqa: E402
from paths import DATA, OUT, PREVIOUS_VERSION, TRAIN_FILE, private, saved  # noqa: E402

df = pd.read_csv(DATA / 'processed' / TRAIN_FILE)
portal_a = Homes(df)

E21 = json.load(open(saved('e21_results.json'), encoding='utf-8'))
CFG = E21['data_config']
PARAMS = E21['results']['XGBoost · tuned']['params']
N_A = len(df)
P10 = grouped_partitions(portal_a.groups)     # those of E22

previous = pd.read_csv(private('processed', f'train_{PREVIOUS_VERSION}.csv'))
others = previous[previous.source != 'portal_a'].copy()
others['group_id'] = 'previous_' + others.group_id.astype(str)     # its numbers mean nothing in this version
COPIES = copies(others, df)
for c in df.columns:
    if c not in others:
        others[c] = np.nan
others = others[df.columns]
new_home = without_copies(COPIES, portal_a.groups)

# Portal A goes first, so that the positions of the partitions stay the same.
homes = Homes(pd.concat([df, others], ignore_index=True))
y, G = homes.y, homes.groups
SOURCE = homes.df.source.astype(str).to_numpy()
EXTRA = np.arange(N_A, len(homes.df))


def mape_fold(tr, te, extra):
    valid = extra[without_copies([COPIES[i - N_A] for i in extra], G[te])]
    _, lp = one_fold(homes, np.concatenate([tr, valid]), te, lambda: xgb(**PARAMS), CFG)
    return mape(y[te], np.exp(lp)), len(valid)


VARIANTS = {
    'Portal A only (E22)': EXTRA[:0],
    '+ Portal C': EXTRA[SOURCE[EXTRA] == 'portal_c'],
    '+ Portal B': EXTRA[SOURCE[EXTRA] == 'portal_b'],
    '+ Portals B and C': EXTRA,
    '+ Portals B and C, only homes that are not in Portal A': EXTRA[new_home],
}
print(f'E24 · Portal A {N_A} · other sources {len(EXTRA)} {others.source.value_counts().to_dict()} · '
      f'{len(P10)} partitions · tuned XGBoost', flush=True)
res = {}
for name, extra in VARIANTS.items():
    r = Parallel(n_jobs=JOBS)(delayed(mape_fold)(tr, te, extra) for tr, te in P10)
    res[name] = np.array([a for a, _ in r])
    txt = f'{name:<64} MAPE {res[name].mean():6.2f} % | extra rows per fold ~{np.mean([b for _, b in r]):5.0f}'
    if name != 'Portal A only (E22)':
        c = compare(res['Portal A only (E22)'], res[name])
        txt += (f' | Δ {c["difference"]:+5.2f} pts | improves in {100 * c["improves"]:3.0f} % | '
                f'Wilcoxon p = {c["wilcoxon"]:.4f} | Nadeau–Bengio p = {c["nadeau_bengio"]:.4f}')
    print(txt, flush=True)
with open(os.path.join(OUT, 'e24_results.json'), 'w', encoding='utf-8') as fh:
    json.dump({k: v.tolist() for k, v in res.items()}, fh, indent=1)
