"""E21: models and techniques on the adopted dataset (`train_2026-12-10.csv`, decisions of E20).

Usage: `python experiments/e21_models.py` (`quick` as an argument: short check of the code).
With `no_price_m2`: no variable is computed from the price of other homes (neither the neighbors' price per m² nor the
correction with the neighbors' error); location enters as latitude and longitude. It answers how much of the result
depends on the prices of comparable homes.
TRAINING data only; the test set is not opened. All variants use the same 10 partitions (GroupKFold 5 × 2 by
`group_id`, SEED 42), MAPE as the metric and one rule: a change gets in if it lowers the MAPE by 0.3 points or more.

Sections:
 1. Model families with the variables adopted in E20 (control: HGB of E20).
 2. Target, loss and training data (on top of the control).
 3. Derived variables (on top of the control).
 4. Optuna tuning of the 3 best families on other partitions (seed 1000), so nothing is chosen and measured on the
    same ones; afterwards they are measured on the usual 10.
 5. Error correction: a second model learns the error of the first (neural network by backpropagation, and a spatial
    correction with the neighbors' error). The error is computed out of fold inside the training part.
 6. Combinations: averages and stacking (positive weights learned inside each fold).
 7. Final comparison against the control: Wilcoxon and the corrected t of Nadeau–Bengio, with Holm; errors by segment.
Everything learned from data (imputation, scaling, neighbors' price per m², residuals) is fitted inside each fold.
"""
import json
import os
import sys
import time
import warnings
from functools import partial

os.environ.setdefault('PYTHONWARNINGS', 'ignore')
import numpy as np
import optuna
import pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import BallTree

warnings.filterwarnings('ignore')
optuna.logging.set_verbosity(optuna.logging.WARNING)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
import candidates  # noqa: E402
from candidates import BASE, CAT, FAMILIES, QUICK, SEED, TorchNet, cat, et, hgb, lgbm, mlp, model, net, rf, svr, xgb  # noqa: E402
from evaluation import JOBS, compare, grouped_partitions, holm  # noqa: E402
from paths import DATA, OUT, TRAIN_FILE  # noqa: E402

NO_PRICE = 'no_price_m2' in sys.argv
df = pd.read_csv(DATA / 'processed' / TRAIN_FILE)
if QUICK:
    df = df.sample(400, random_state=SEED).reset_index(drop=True)
homes = candidates.Homes(df, NO_PRICE)
y, LY, G, COORDS = homes.y, homes.log_y, homes.groups, homes.coords
one_fold, matrix = partial(candidates.one_fold, homes), partial(candidates.matrix, homes)

F = grouped_partitions(G, 5, range(SEED, SEED + (1 if QUICK else 2)))     # the usual 10: everything is measured here
FT = grouped_partitions(G, 5, [1000])                                     # another 5: tuning happens here (section 4)


# ---------------------------------------------------------------- evaluation
def inner_oof(tr, make_model, cfg, seed=SEED + 7):
    """Out-of-fold prediction inside the training part `tr` (to correct errors and stack without seeing the validation)."""
    p = np.zeros(len(tr))
    for a, b in GroupKFold(n_splits=5, shuffle=True, random_state=seed).split(tr, groups=G[tr]):
        p[b] = one_fold(tr[a], tr[b], make_model, cfg)[1]
    return p


def gather(res):
    s, n, pf = np.zeros(len(y)), np.zeros(len(y)), []
    for te, p in res:
        s[te] += p
        n[te] += 1
        pf.append(np.mean(np.abs(np.exp(p) - y[te]) / y[te]))
    return s / n, np.array(pf)


RESULTS, OOF = {}, {}


def measure(name, res, extra=None):
    lp, pf = gather(res)
    ape = np.abs(np.exp(lp) - y) / y
    ctrl = RESULTS.get('HGB (control, E20)')
    r = dict(mape=100 * ape.mean(), median=100 * np.median(ape), within10=100 * (ape <= .1).mean(),
             per_fold=(100 * pf).tolist(), **(extra or {}))
    txt = f'{name:<58} MAPE {r["mape"]:6.2f} % | median {r["median"]:5.2f} % | ≤10 % {r["within10"]:4.1f} %'
    if ctrl and name != 'HGB (control, E20)':
        d = np.array(r['per_fold']) - np.array(ctrl['per_fold'])
        txt += f' | Δ {d.mean():+5.2f} pts, best in {(d < 0).sum()}/{len(d)}'
    print(txt, flush=True)
    RESULTS[name], OOF[name] = r, lp
    return r


def evaluate(name, make_model, cfg=None, parts=None, extra=None):
    cfg = cfg or {}
    t0 = time.time()
    res = Parallel(n_jobs=JOBS)(delayed(one_fold)(tr, te, make_model, cfg) for tr, te in (parts or F))
    return measure(name, res, {'seconds': round(time.time() - t0), **(extra or {})})


def section(t):
    print(f'\n=== {t}', flush=True)


# ---------------------------------------------------------------- 1. families
print(('WITHOUT PRICE PER M² (with latitude and longitude) · ' if NO_PRICE else "WITH THE NEIGHBORS' PRICE PER M² · ")
      + f'E21 · {len(df)} training properties · {len(F)} partitions · {len(BASE) + len(homes.keywords) + len(homes.coordinates) + len(homes.k_default) + len(CAT)} '
      f'adopted variables · rule: lower it by 0.3 points', flush=True)
section('1. Model families (same variables and partitions)')
for name, (make_model, cfg) in FAMILIES.items():
    try:
        evaluate(name, make_model, cfg)
    except Exception as e:  # a family that fails does not stop the others
        print(f'{name:<58} FAILED: {type(e).__name__}: {e}', flush=True)

# ---------------------------------------------------------------- 2. target, loss and data
section('2. Target, loss and training data (on top of the control)')
evaluate('HGB · target log(price per m²)', hgb, {'ppm': True})
evaluate('HGB · squared loss', lambda: hgb(loss='squared_error'))
evaluate('HGB · no price/m² outliers in training', hgb, {'no_outliers': True})
evaluate('HGB · weights 1/√price (more weight on cheap homes)', hgb, {'weighted': True})

# ---------------------------------------------------------------- 3. derived variables
section('3. Derived variables (on top of the control)')
VARIANTS = {
    'HGB · neighbors k = 5': {'k': [5]},
    'HGB · neighbors k = 20': {'k': [20]},
    'HGB · neighbors k = 5, 10 and 20': {'k': [5, 10, 20]},
    'HGB · + neighbors of the same type (k = 10)': {'k_type': 10},
    'HGB · + m² per bedroom and bathrooms per bedroom': {'ratios': True},
    'HGB · + latitude and longitude': {'more': ['latitude', 'longitude']},
}
if NO_PRICE:  # without variables computed from prices; the coordinates are already in every model
    VARIANTS = {n: c for n, c in VARIANTS.items() if not ({'k', 'k_type', 'more'} & set(c))}
for name, cfg in VARIANTS.items():
    evaluate(name, hgb, cfg)
ctrl = RESULTS['HGB (control, E20)']['mape']
candidates = {n: c for n, c in {**VARIANTS, 'HGB · target log(price per m²)': {'ppm': True},
                                'HGB · no price/m² outliers in training': {'no_outliers': True}}.items()
              if ctrl - RESULTS[n]['mape'] >= 0.3}
CFG = {}
for c in candidates.values():
    CFG.update(c)
if len(candidates) > 1:
    evaluate('HGB · changes from 2 and 3 that pass, together', hgb, CFG)
    if ctrl - RESULTS['HGB · changes from 2 and 3 that pass, together']['mape'] < 0.3:
        CFG = candidates[min(candidates, key=lambda n: RESULTS[n]['mape'])]
print('Data configuration used from here on:', CFG or 'the control one', flush=True)

# ---------------------------------------------------------------- 4. tuning
section('4. Tuning with Optuna on other partitions (seed 1000), measured on the usual 10')
SPACES = {
    'HGB (control, E20)': lambda t: hgb(
        loss=t.suggest_categorical('loss', ['absolute_error', 'squared_error']),
        learning_rate=t.suggest_float('learning_rate', 0.01, 0.2, log=True),
        max_iter=t.suggest_int('max_iter', 200, 1500, step=100),
        max_leaf_nodes=t.suggest_int('max_leaf_nodes', 8, 64, log=True),
        min_samples_leaf=t.suggest_int('min_samples_leaf', 5, 50, log=True),
        l2_regularization=t.suggest_float('l2_regularization', 1e-3, 10, log=True),
        max_features=t.suggest_float('max_features', 0.3, 1.0)),
    'Random Forest': lambda t: rf(max_features=t.suggest_float('max_features', 0.15, 1.0),
                                  min_samples_leaf=t.suggest_int('min_samples_leaf', 1, 10)),
    'Extra Trees': lambda t: et(max_features=t.suggest_float('max_features', 0.15, 1.0),
                                min_samples_leaf=t.suggest_int('min_samples_leaf', 1, 10)),
    'XGBoost': lambda t: xgb(learning_rate=t.suggest_float('learning_rate', 0.01, 0.2, log=True),
                             n_estimators=t.suggest_int('n_estimators', 200, 1500, step=100),
                             max_depth=t.suggest_int('max_depth', 2, 8),
                             min_child_weight=t.suggest_float('min_child_weight', 1, 20, log=True),
                             subsample=t.suggest_float('subsample', 0.5, 1.0),
                             colsample_bytree=t.suggest_float('colsample_bytree', 0.3, 1.0),
                             reg_lambda=t.suggest_float('reg_lambda', 1e-3, 30, log=True),
                             objective=t.suggest_categorical('objective', ['reg:absoluteerror', 'reg:squarederror'])),
    'LightGBM': lambda t: lgbm(learning_rate=t.suggest_float('learning_rate', 0.01, 0.2, log=True),
                               n_estimators=t.suggest_int('n_estimators', 200, 1500, step=100),
                               num_leaves=t.suggest_int('num_leaves', 4, 64, log=True),
                               min_child_samples=t.suggest_int('min_child_samples', 5, 50, log=True),
                               subsample=t.suggest_float('subsample', 0.5, 1.0),
                               colsample_bytree=t.suggest_float('colsample_bytree', 0.3, 1.0),
                               reg_lambda=t.suggest_float('reg_lambda', 1e-3, 30, log=True),
                               objective=t.suggest_categorical('objective', ['l1', 'l2', 'huber'])),
    'CatBoost': lambda t: cat(learning_rate=t.suggest_float('learning_rate', 0.01, 0.2, log=True),
                              iterations=t.suggest_int('iterations', 300, 2000, step=100),
                              depth=t.suggest_int('depth', 3, 8),
                              l2_leaf_reg=t.suggest_float('l2_leaf_reg', 0.5, 30, log=True),
                              loss_function=t.suggest_categorical('loss_function', ['RMSE', 'MAE'])),
    'SVR (RBF)': lambda t: svr(C=t.suggest_float('C', 0.1, 100, log=True), epsilon=t.suggest_float('epsilon', 0.005, 0.3, log=True),
                               gamma=t.suggest_float('gamma', 1e-3, 0.3, log=True)),
    'sklearn neural network (MLP, backpropagation)': lambda t: mlp(
        hidden_layer_sizes=tuple([t.suggest_int('width', 16, 256, log=True)] * t.suggest_int('layers', 1, 3)),
        alpha=t.suggest_float('alpha', 1e-5, 10, log=True),
        learning_rate_init=t.suggest_float('learning_rate_init', 1e-4, 1e-2, log=True),
        activation=t.suggest_categorical('activation', ['relu', 'tanh'])),
    'PyTorch neural network (L1, dropout, 5 seeds)': lambda t: net(
        layers=tuple([t.suggest_int('width', 16, 256, log=True)] * t.suggest_int('layers', 1, 3)),
        dropout=t.suggest_float('dropout', 0.0, 0.5), lr=t.suggest_float('lr', 1e-4, 1e-2, log=True),
        wd=t.suggest_float('wd', 1e-6, 1e-1, log=True), loss_name=t.suggest_categorical('loss_name', ['l1', 'huber']),
        seeds=1),
}
TRIALS = 6 if QUICK else 40
tunable = sorted([n for n in SPACES if n in RESULTS], key=lambda n: RESULTS[n]['mape'])[:3]
print('The 3 best families of section 1 are tuned:', tunable, flush=True)
TUNED = {}
for name in tunable:
    space = SPACES[name]

    def objective_fn(trial, space=space):
        space(trial)                 # the parameters are chosen here, in the main process, and stay in the study
        p = dict(trial.params)         # the training processes receive those fixed values
        res = Parallel(n_jobs=JOBS)(delayed(one_fold)(tr, te, lambda p=p: space(optuna.trial.FixedTrial(p)), CFG)
                                  for tr, te in FT)
        return 100 * gather(res)[1].mean()

    study = optuna.create_study(direction='minimize', sampler=optuna.samplers.TPESampler(seed=SEED))
    study.optimize(objective_fn, n_trials=TRIALS)
    best = study.best_params
    if name.startswith('PyTorch neural network'):  # when measuring, 5 seeds instead of 1
        make_model = (lambda m=best: net(layers=tuple([m['width']] * m['layers']), dropout=m['dropout'], lr=m['lr'],
                                         wd=m['wd'], loss_name=m['loss_name']))
    else:
        make_model = (lambda m=best, e=space: e(optuna.trial.FixedTrial(m)))
    TUNED[name] = make_model
    evaluate(f'{name} · tuned', make_model, CFG, extra={'params': best, 'mape_tuned': study.best_value})

# ---------------------------------------------------------------- 5. error correction
section('5. Error correction: a second model learns the error of the first')
best_name = min([n for n in RESULTS if n.endswith('· tuned')] or ['HGB (control, E20)'],
                key=lambda n: RESULTS[n]['mape'])
best_maker = TUNED.get(best_name.replace(' · tuned', ''), hgb)
print('First model:', best_name, flush=True)


def correct_fold(tr, te, corrector):
    pin = inner_oof(tr, best_maker, CFG)            # out-of-fold prediction inside the training part
    r = LY[tr] - pin                               # its error, in log
    _, pte = one_fold(tr, te, best_maker, CFG)
    if corrector == 'spatial':                    # median error of the 10 geographic neighbors in training
        corr = np.zeros(len(te))
        ok_tr = ~np.isnan(COORDS[tr, 0])
        tree = BallTree(np.radians(COORDS[tr][ok_tr]), metric='haversine')
        ok = ~np.isnan(COORDS[te, 0])
        if ok.any():
            _, v = tree.query(np.radians(COORDS[te][ok]), k=10)
            corr[ok] = np.median(r[ok_tr][v], axis=1)
        return te, pte + corr
    X = matrix(tr, te, CFG)
    Xtr, Xte = X.iloc[tr].assign(prediction=pin), X.iloc[te].assign(prediction=pte)
    m = (model(TorchNet(layers=(32,), dropout=0.2, wd=1e-3, loss_name='huber', **({'seeds': 2, 'epochs': 60} if QUICK else {})),
               scale=True) if corrector == 'net' else hgb(max_iter=200, learning_rate=0.03, min_samples_leaf=30))
    m.fit(Xtr, r)
    return te, pte + m.predict(Xte)


for name, c in [('+ correction with a neural network (PyTorch) on the error', 'net'),
                ('+ spatial correction (error of the 10 neighbors)', 'spatial'),
                ('+ correction with a second HGB on the error', 'hgb')]:
    if NO_PRICE and c == 'spatial':  # uses the error (and so the price) of the neighbors: left out in this mode
        continue
    t0 = time.time()
    measure(f'{best_name} {name}', Parallel(n_jobs=JOBS)(delayed(correct_fold)(tr, te, c) for tr, te in F),
            {'seconds': round(time.time() - t0)})

# ---------------------------------------------------------------- 6. combinations
section('6. Model combinations')
good_models = sorted([n for n in RESULTS if '·' not in n or n.endswith('· tuned')],
                     key=lambda n: RESULTS[n]['mape'])
top = []
for n in good_models:  # the 4 best from different families
    fam = n.replace(' · tuned', '')
    if fam not in [t.replace(' · tuned', '') for t in top]:
        top.append(n)
    if len(top) == 4:
        break
print('Best ones from different families:', top, flush=True)
corr = np.corrcoef([OOF[n] - LY for n in top])
print('Correlation of their errors:', np.round(corr[np.triu_indices(len(top), 1)], 2).tolist(), flush=True)
for k in (2, 3, 4):
    lp = np.mean([OOF[n] for n in top[:k]], axis=0)
    ape = np.abs(np.exp(lp) - y) / y
    # MAPE per partition: the out-of-fold average has no partition of its own; it is rebuilt per fold
    res = [(te, lp[te]) for tr, te in F]
    measure(f'Mean of the {k} best from different families', res)


def maker_of(n):
    fam = n.replace(' · tuned', '')
    return TUNED.get(fam) or FAMILIES[fam][0]


def stack_fold(tr, te):
    bases = [maker_of(n) for n in top]
    Ztr = np.column_stack([inner_oof(tr, h, CFG) for h in bases])
    Zte = np.column_stack([one_fold(tr, te, h, CFG)[1] for h in bases])
    meta = LinearRegression(positive=True).fit(Ztr, LY[tr])
    return te, meta.predict(Zte)


t0 = time.time()
measure('Stacking (positive weights learned inside each fold)', Parallel(n_jobs=JOBS)(delayed(stack_fold)(tr, te) for tr, te in F),
        {'seconds': round(time.time() - t0)})

# ---------------------------------------------------------------- 7. final comparison
section('7. Final comparison against the control (Holm over the best 5)')
ctrl_pf = np.array(RESULTS['HGB (control, E20)']['per_fold'])
best_ones = sorted([n for n in RESULTS if n != 'HGB (control, E20)'], key=lambda n: RESULTS[n]['mape'])[:5]
rows = [compare(ctrl_pf, RESULTS[n]['per_fold'], folds=5) for n in best_ones]
for n, r, adjusted in zip(best_ones, rows, holm([r['nadeau_bengio'] for r in rows])):
    print(f'{n:<70} Δ {r["difference"]:+5.2f} pts | Wilcoxon p = {r["wilcoxon"]:.3f} | Nadeau–Bengio p = '
          f'{r["nadeau_bengio"]:.3f} (Holm {adjusted:.3f})', flush=True)
    RESULTS[n]['test_vs_control'] = dict(wilcoxon=r['wilcoxon'], nadeau_bengio=r['nadeau_bengio'], holm=adjusted)

print('\nError by segment (MAPE %): control against the best', flush=True)
best = best_ones[0]
seg = pd.DataFrame({'sector': df.sector, 'property_type': df.property_type,
                    'price': pd.qcut(y, 5, labels=['1 (cheapest)', '2', '3', '4', '5 (most expensive)']),
                    'coordinates': np.where(np.isnan(COORDS[:, 0]), 'without', 'with_'),
                    'control': 100 * np.abs(np.exp(OOF['HGB (control, E20)']) - y) / y,
                    'best': 100 * np.abs(np.exp(OOF[best]) - y) / y})
for col in ['sector', 'property_type', 'price', 'coordinates']:
    print(seg.groupby(col, observed=True)[['control', 'best']].mean().round(1).assign(n=seg[col].value_counts()).to_string(), flush=True)

os.makedirs(OUT, exist_ok=True)
with open(os.path.join(OUT, f'e21_results{"_no_price_m2" if NO_PRICE else ""}{"_quick" if QUICK else ""}.json'), 'w', encoding='utf-8') as fh:
    json.dump({'data_config': CFG, 'results': RESULTS}, fh, indent=1, ensure_ascii=False, default=float)
print('\nBest:', best, f'{RESULTS[best]["mape"]:.2f} %', flush=True)
