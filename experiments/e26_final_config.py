"""E26: final XGBoost configuration and its formal comparison with Random Forest.

Why it exists: in E25, the best Optuna configuration for XGBoost (MAPE 17.52 % on its 5 × 2 partitions) gave 17.75 % on
the 100 partitions of the comparison, and the best 5 gave between 17.67 and 17.77 %. The parameters tuned in E21 (another
search, also on partitions different from those of the comparison) gave 17.50 %. The hyperparameter surface is flat
(differences < 0.3 points, the adoption rule) and the best of each search is slightly overfitted to its own partitions.
The E21 configuration stays.
1. Filter curve: 10 × 10 MAPE against the percentage of variables SelectPercentile lets through (10 … 100 %). The
   smallest percentage whose MAPE is ≤ 0.05 points from the best is chosen (fewer variables, same error).
2. 10 × 10 comparison of the final XGBoost with the Random Forest optimized in E25: Wilcoxon and Nadeau–Bengio, MAPE
   and MAE.
3. Learning curve of both.
4. Variables the filter lets through.
Training data only. Usage: `python experiments/e26_final_config.py`.
"""
import json
import os
import warnings

os.environ.setdefault('PYTHONWARNINGS', 'ignore')
import numpy as np
from joblib import Parallel, delayed
from scipy import stats
from sklearn.model_selection import GroupKFold, learning_curve

warnings.filterwarnings('ignore')
from final_protocol import G, P_CMP, SEED, X, fold, make, y  # noqa: E402
from evaluation import JOBS, corrected_t  # noqa: E402  (final_protocol adds src/ to the path)
from paths import OUT, VERSION, saved  # noqa: E402

E21 = json.load(open(saved('e21_results.json'), encoding='utf-8'))
XGB_E21 = E21['results']['XGBoost · tuned']['params']
E25 = json.load(open(saved(f'final_model_{VERSION}.json'), encoding='utf-8'))
RF_E25 = E25['optimization']['Random Forest']['params']
output = {'xgboost_e21': XGB_E21, 'random_forest_e25': RF_E25, 'filter_curve': {}, 'comparison': {}, 'curve': {}}


def mape_10x10(name, p):
    r = Parallel(n_jobs=JOBS)(delayed(fold)(name, p, tr, te) for tr, te in P_CMP)
    return {k: [m[k] for m in r] for k in r[0]}


# ------------------------------------------------------------------ 1. filter curve
for pct in range(10, 101, 10):
    r = mape_10x10('XGBoost', {**XGB_E21, 'percentile': pct})
    output['filter_curve'][pct] = {k: float(np.mean(v)) for k, v in r.items()}
    print(f'Filter {pct:3d} %: MAPE {np.mean(r["mape"]):.2f} % | MAE USD {np.mean(r["mae"]):,.0f}', flush=True)
curve = {p: v['mape'] for p, v in output['filter_curve'].items()}
best = min(curve.values())
PCT = min(p for p, v in curve.items() if v <= best + 0.05)
FINAL = {'XGBoost': {**XGB_E21, 'percentile': PCT}, 'Random Forest': RF_E25}
output['final'] = FINAL
print(f'Chosen percentage: {PCT} % (MAPE {curve[PCT]:.2f}; the best, {best:.2f})', flush=True)

# ------------------------------------------------------------------ 2. 10 × 10 comparison
for name, p in FINAL.items():
    output['comparison'][name] = mape_10x10(name, p)
    m = {k: np.mean(v) for k, v in output['comparison'][name].items()}
    print(f'{name:<14} 10 × 10: MAPE {m["mape"]:.2f} % | MAE USD {m["mae"]:,.0f} | RMSE USD {m["rmse"]:,.0f} | '
          f'R² {m["r2"]:.3f}', flush=True)
output['tests'] = {}
for metric in ('mape', 'mae'):
    a, b = (np.array(output['comparison'][n][metric]) for n in FINAL)
    d = a - b
    w = stats.wilcoxon(a, b)
    t, pnb = corrected_t(d)
    output['tests'][metric] = {'wilcoxon_statistic': float(w.statistic), 'wilcoxon_p': float(w.pvalue),
                               'nadeau_bengio_t': t, 'nadeau_bengio_p': pnb, 'mean_difference': float(d.mean()),
                               'xgboost_wins_pct': float((d < 0).mean() * 100)}
    print(f'XGBoost − Random Forest in {metric.upper()}: {d.mean():+.3f} | XGBoost wins in {(d < 0).mean() * 100:.0f} % | '
          f'Wilcoxon p = {w.pvalue:.2e} | Nadeau–Bengio p = {pnb:.2e}', flush=True)

# ------------------------------------------------------------------ 3. learning curve
sizes = np.linspace(0.1, 1.0, 8)
cv = GroupKFold(n_splits=5, shuffle=True, random_state=SEED)
for name, p in FINAL.items():
    res = {}
    for metric, short in (('neg_mean_absolute_percentage_error', 'mape'), ('neg_mean_absolute_error', 'mae')):
        n, tr_err, val = learning_curve(make(name, p), X, y, groups=G, cv=cv, train_sizes=sizes, scoring=metric,
                                        n_jobs=JOBS, shuffle=True, random_state=SEED)
        f = 100 if short == 'mape' else 1
        res['n'] = n.tolist()
        res[f'{short}_train'] = (-f * tr_err).tolist()
        res[f'{short}_validation'] = (-f * val).tolist()
    output['curve'][name] = res
    print(f'{name:<14} curve: with {res["n"][0]} homes validation MAPE {np.mean(res["mape_validation"][0]):.1f} % → '
          f'with {res["n"][-1]}: {np.mean(res["mape_validation"][-1]):.1f} % '
          f'(training {np.mean(res["mape_train"][-1]):.1f} %)', flush=True)

# ------------------------------------------------------------------ 4. variables that pass the filter
final = make('XGBoost', FINAL['XGBoost']).fit(X, y)
steps = final.regressor_.named_steps
names = list(map(str, steps['pre'].get_feature_names_out()))
passes = steps['filter'].get_support()
output['filter'] = {'kept': [n for n, s in zip(names, passes) if s], 'dropped': [n for n, s in zip(names, passes) if not s],
                    'f_score': dict(zip(names, map(float, np.nan_to_num(steps['filter'].scores_))))}
print(f'Filter {PCT} %: kept {passes.sum()} of {len(passes)}; dropped: {output["filter"]["dropped"]}', flush=True)

filename = f'final_config_{VERSION}.json'
with open(os.path.join(OUT, filename), 'w', encoding='utf-8') as fh:
    json.dump(output, fh, indent=1, ensure_ascii=False, default=float)
print('END E26', flush=True)
