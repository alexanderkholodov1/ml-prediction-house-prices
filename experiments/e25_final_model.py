"""E25: protocol of the final model: XGBoost against Random Forest with the pipeline of `src/model.py`.

The final model is a tuned XGBoost with the neighbors' price per m² and no weights; the comparison technique is Random
Forest. To make the comparison fair, both are optimized with the same protocol and the same pipeline (with the filter).

1. Optuna (TPE, seed 42) for each model, with the filter percentage as one more hyperparameter: XGBoost 60 trials,
   Random Forest 40. Each trial is measured with repeated grouped cross-validation 5 × 2 (seed 1000: partitions
   different from those of the comparison). With 10 × 10, 60 trials × 100 fits would be 6 000 fits per model.
   The studies are saved (SQLite) to plot them in the notebook.
2. 10 × 10 comparison (seed 42, that of E22): MAPE, MAE, RMSE and R² per partition; paired Wilcoxon (α = 0.05) and the
   corrected t of Nadeau–Bengio over the 100 pairs.
3. Learning curve of the two optimized models (MAPE and MAE on training and validation, GroupKFold 5).
4. Variables the filter lets through in the model fitted on the whole training set.
Training data only: the test set is not opened. Usage: `python experiments/e25_final_model.py`.
"""
import json
import os
import time
import warnings

os.environ.setdefault('PYTHONWARNINGS', 'ignore')
import numpy as np
import optuna
from joblib import Parallel, delayed
from scipy import stats
from sklearn.model_selection import GroupKFold, learning_curve

warnings.filterwarnings('ignore')
optuna.logging.set_verbosity(optuna.logging.WARNING)
from final_protocol import G, P_CMP, P_OPT, QUICK, SEED, SPACES, X, df, fold, make, y  # noqa: E402
from evaluation import JOBS, corrected_t  # noqa: E402  (final_protocol adds src/ to the path)
from paths import OUT, VERSION  # noqa: E402

os.makedirs(OUT, exist_ok=True)
result = {'dataset_date': VERSION, 'seed': SEED, 'optimization': {}, 'comparison': {}, 'curve': {}}
print(f'E25 · {len(df)} properties · optimization on {len(P_OPT)} partitions · comparison on {len(P_CMP)}', flush=True)

# ------------------------------------------------------------------ 1. optimization
best_ones = {}
for name, (_, space, trials) in SPACES.items():
    filename = f'optuna_{name.lower().replace(" ", "_")}_final_model_{VERSION}{"_quick" if QUICK else ""}.db'
    path = os.path.join(OUT, filename)
    study = optuna.create_study(study_name=name, direction='minimize', load_if_exists=True,
                                storage='sqlite:///' + path.replace(os.sep, '/'), sampler=optuna.samplers.TPESampler(seed=SEED))
    t0 = time.time()

    def objective_fn(trial, name=name, space=space):
        p = space(trial)
        r = Parallel(n_jobs=JOBS)(delayed(fold)(name, p, tr, te) for tr, te in P_OPT)
        trial.set_user_attr('mae', float(np.mean([m['mae'] for m in r])))
        return float(np.mean([m['mape'] for m in r]))

    missing = trials - len(study.trials)
    if missing > 0:
        study.optimize(objective_fn, n_trials=missing)
    best_ones[name] = {**study.best_params}
    result['optimization'][name] = {'best_mape': study.best_value, 'params': study.best_params,
                                    'trials': len(study.trials), 'seconds': round(time.time() - t0)}
    print(f'{name:<14} optimized: MAPE {study.best_value:.2f} % in {len(study.trials)} trials | '
          f'{study.best_params}', flush=True)

# ------------------------------------------------------------------ 2. 10 × 10 comparison
for name in SPACES:
    t0 = time.time()
    r = Parallel(n_jobs=JOBS)(delayed(fold)(name, best_ones[name], tr, te) for tr, te in P_CMP)
    result['comparison'][name] = {k: [m[k] for m in r] for k in r[0]}
    med = {k: np.mean(v) for k, v in result['comparison'][name].items()}
    print(f'{name:<14} 10 × 10: MAPE {med["mape"]:.2f} % | MAE USD {med["mae"]:,.0f} | RMSE USD {med["rmse"]:,.0f} | '
          f'R² {med["r2"]:.3f} | {round(time.time() - t0)} s', flush=True)
tests = {}
for metric in ('mape', 'mae'):
    a, b = (np.array(result['comparison'][n][metric]) for n in SPACES)
    d = a - b
    w = stats.wilcoxon(a, b)
    t, p = corrected_t(d)
    tests[metric] = {'wilcoxon_statistic': float(w.statistic), 'wilcoxon_p': float(w.pvalue),
                     'nadeau_bengio_t': t, 'nadeau_bengio_p': p,
                     'mean_difference': float(d.mean()), 'xgboost_wins_pct': float((d < 0).mean() * 100)}
    print(f'XGBoost − Random Forest in {metric.upper()}: {d.mean():+.3f} | XGBoost wins in {(d < 0).mean() * 100:.0f} % | '
          f'Wilcoxon p = {w.pvalue:.2e} | Nadeau–Bengio p = {tests[metric]["nadeau_bengio_p"]:.2e}', flush=True)
result['tests'] = tests

# ------------------------------------------------------------------ 3. learning curve
sizes = np.linspace(0.1, 1.0, 4 if QUICK else 8)
cv = GroupKFold(n_splits=5, shuffle=True, random_state=SEED)
for name in SPACES:
    t0 = time.time()
    n, tr_err, val = learning_curve(make(name, best_ones[name]), X, y, groups=G, cv=cv, train_sizes=sizes,
                                    scoring='neg_mean_absolute_percentage_error', n_jobs=JOBS, shuffle=True, random_state=SEED)
    _, tr_mae, val_mae = learning_curve(make(name, best_ones[name]), X, y, groups=G, cv=cv, train_sizes=sizes,
                                        scoring='neg_mean_absolute_error', n_jobs=JOBS, shuffle=True, random_state=SEED)
    result['curve'][name] = {'n': n.tolist(), 'mape_train': (-100 * tr_err).tolist(),
                             'mape_validation': (-100 * val).tolist(), 'mae_train': (-tr_mae).tolist(),
                             'mae_validation': (-val_mae).tolist()}
    print(f'{name:<14} curve: with {n[0]} homes validation MAPE {-100 * val[0].mean():.1f} % → with {n[-1]}: '
          f'{-100 * val[-1].mean():.1f} % (training {-100 * tr_err[-1].mean():.1f} %) | {round(time.time() - t0)} s', flush=True)

# ------------------------------------------------------------------ 4. variables that pass the filter
final = make('XGBoost', best_ones['XGBoost']).fit(X, y)
steps = final.regressor_.named_steps
names = steps['pre'].get_feature_names_out()
passes = steps['filter'].get_support()
result['filter'] = {'kept': [str(n) for n, s in zip(names, passes) if s],
                    'dropped': [str(n) for n, s in zip(names, passes) if not s],
                    'f_score': dict(zip(map(str, names), map(float, np.nan_to_num(steps['filter'].scores_))))}
print(f'Filter (percentile {best_ones["XGBoost"]["percentile"]}): kept {passes.sum()} of {len(passes)} variables; dropped: '
      f'{result["filter"]["dropped"]}', flush=True)

filename = f'final_model_{VERSION}{"_quick" if QUICK else ""}.json'
with open(os.path.join(OUT, filename), 'w', encoding='utf-8') as fh:
    json.dump(result, fh, indent=1, ensure_ascii=False, default=float)
print('END E25', flush=True)
