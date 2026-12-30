"""E32: two questions that E31 left open. Nothing is decided here: the final model was already evaluated on the test set.

1. Is the advantage of XGBoost over a linear model only that E31 used a very plain one? Stronger linear models are measured on
   the 50 partitions of E31: Ridge with its penalty tuned, with curves of the area and interactions with sector and type, and a
   linear model of the median, which minimizes the same absolute error as XGBoost. The same loop measures the neighbors step
   with enough candidates (when training, a home in a project of many units is left with fewer than 10 neighbors, or none).
2. How optimistic is the validation error? Variables, hyperparameters and filter were chosen with the same homes that measure
   it. In a nested cross-validation, everything is chosen again inside each outer training set (30 trials of Optuna on 5 inner
   folds, which also decide whether the keywords, the bedrooms and parking spaces, and the neighbors enter), and the outer
   fold only measures. The outer partitions are new: 2 repetitions × 10 folds, seeds 5000 and 5001.
Usage: `python experiments/e32_nested.py` (about an hour) or `quick` (a few folds and trials).
"""
import hashlib
import json
import os
import sys
import warnings

import numpy as np
import optuna
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import QuantileRegressor, Ridge, RidgeCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler
from xgboost import XGBRegressor

warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
import model  # noqa: E402
from evaluation import JOBS, corrected_t, grouped_partitions, mape, metrics  # noqa: E402
from neighbors import NeighborsPriceM2  # noqa: E402
from paths import DATA, OUT, TRAIN_FILE, VERSION, saved  # noqa: E402

QUICK = 'quick' in sys.argv
SEED = 42
CONFIG = json.load(open(saved(f'final_config_{VERSION}.json'), encoding='utf-8'))['final']['XGBoost']
XGB = {k: v for k, v in CONFIG.items() if k != 'percentile'}
GROUPS_OF_VARIABLES = {'keywords': model.KEYWORDS, 'bedrooms_parking': ['bedrooms', 'parking_spaces'], 'neighbors': ['neighbors_price_m2']}

df = pd.read_csv(DATA / 'processed' / TRAIN_FILE, low_memory=False)
X, y = model.prepare(df), df.price_usd.to_numpy(float)
G = X.group_id.to_numpy()


def final_model():
    return model.pipeline(XGBRegressor(**XGB, n_jobs=1, random_state=SEED), CONFIG['percentile'])


# ---------------------------------------------------------------- 1. stronger linear models, and the neighbors step
class EnoughNeighbors(NeighborsPriceM2):
    """The same step, asking for enough candidates to keep k after removing the home's own project."""

    def _medians(self, X, exclude_group):
        if not exclude_group:
            return super()._medians(X, False)
        coord, own = X[['latitude', 'longitude']].to_numpy(float), X[self.group].astype(str).to_numpy()
        out, located = np.full(len(X), np.nan), np.flatnonzero(~np.isnan(coord[:, 0]))
        largest = pd.Series(self.groups_).value_counts().max()
        _, near = self.tree_.query(np.radians(coord[located]), k=min(self.k + max(8, largest), len(self.ppm_)))
        for row, candidates in zip(located, near):
            out[row] = np.median(self.ppm_[[c for c in candidates if self.groups_[c] != own[row]][:self.k]])
        return out


class CurvesAndInteractions(BaseEstimator, TransformerMixin):
    """Adds a cubic spline of each log area, and one intercept and slope of the area for each sector and type."""

    def fit(self, Z, y=None):
        self.spline_ = SplineTransformer(n_knots=5, extrapolation='linear').fit(Z[:, :2])       # the areas come first
        return self

    def transform(self, Z):
        areas, sector, kind = Z[:, :2], Z[:, -5:-2], Z[:, -2:]                                  # and the one-hot columns last
        cell = np.einsum('ni,nj->nij', sector, kind).reshape(len(Z), -1)
        return np.hstack([Z, self.spline_.transform(areas), cell, cell * areas[:, [0]], cell * areas[:, [1]]])


def linear(estimator, curves=False):
    steps = [('curves', CurvesAndInteractions())] if curves else []
    return model.pipeline(Pipeline([*steps, ('scale', StandardScaler()), ('linear', estimator)]), 100)


def with_enough_neighbors():
    pipe = final_model()
    pipe.regressor.steps[0] = ('neighbors', EnoughNeighbors(k=10))
    return pipe


PENALTIES = np.logspace(-1, 3, 13)
MEDIAN = dict(quantile=0.5, alpha=1e-3, solver='highs')
MODELS = {
    'final model': final_model,
    'final model, enough neighbors': with_enough_neighbors,
    'Ridge (E31)': lambda: linear(Ridge(alpha=10)),
    'Ridge, tuned': lambda: linear(RidgeCV(PENALTIES)),
    'Ridge, tuned, curves and interactions': lambda: linear(RidgeCV(PENALTIES), curves=True),
    'linear model of the median': lambda: linear(QuantileRegressor(**MEDIAN)),
    'linear model of the median, curves and interactions': lambda: linear(QuantileRegressor(**MEDIAN), curves=True),
}


def predict(name, train, validation):
    return MODELS[name]().fit(X.iloc[train], y[train]).predict(X.iloc[validation])


def compare_linear():
    parts, rows, reference = grouped_partitions(G, seeds=range(5000, 5001 if QUICK else 5005)), {}, None
    for name in MODELS:
        predicted = Parallel(n_jobs=JOBS)(delayed(predict)(name, a, b) for a, b in parts)
        folds = pd.DataFrame([metrics(y[b], p) for p, (_, b) in zip(predicted, parts)])
        errors = np.concatenate([np.abs(p - y[b]) for p, (_, b) in zip(predicted, parts)])
        real = np.concatenate([y[b] for _, b in parts])
        reference = folds['mape'] if reference is None else reference
        difference = folds['mape'] - reference
        rows[name] = {'mape': folds['mape'].mean(), 'median': 100 * np.median(errors / real), 'mae': errors.mean(), 'r2': folds['r2'].mean(),
                      'difference': difference.mean(), 'nadeau_bengio_p': corrected_t(difference)[1] if difference.any() else None}
        print(f'{name:<52}', {k: round(float(v), 3) for k, v in rows[name].items() if v is not None}, flush=True)
    return rows


# ---------------------------------------------------------------- 2. nested cross-validation
def build(p):
    drop = [c for name, columns in GROUPS_OF_VARIABLES.items() if not p[name] for c in columns]
    parameters = {k: v for k, v in p.items() if k not in GROUPS_OF_VARIABLES and k != 'percentile'}
    return model.pipeline(XGBRegressor(**parameters, n_jobs=1, random_state=SEED), p['percentile'], drop=drop)


def suggest(trial):
    return dict(percentile=trial.suggest_int('percentile', 20, 100, step=10),
                n_estimators=trial.suggest_int('n_estimators', 200, 1500, step=100),
                learning_rate=trial.suggest_float('learning_rate', 0.01, 0.2, log=True),
                max_depth=trial.suggest_int('max_depth', 2, 8),
                min_child_weight=trial.suggest_float('min_child_weight', 1, 20, log=True),
                subsample=trial.suggest_float('subsample', 0.5, 1),
                colsample_bytree=trial.suggest_float('colsample_bytree', 0.3, 1),
                reg_lambda=trial.suggest_float('reg_lambda', 1e-3, 30, log=True),
                objective=trial.suggest_categorical('objective', ['reg:absoluteerror', 'reg:squarederror']),
                **{name: trial.suggest_categorical(name, [True, False]) for name in GROUPS_OF_VARIABLES})


def outer_fold(number, train, validation):
    """Chooses everything again with the outer training homes, and measures the result on homes that chose nothing."""
    optuna.logging.set_verbosity(optuna.logging.ERROR)
    inner = [(train[a], train[b]) for a, b in grouped_partitions(G[train], folds=5, seeds=[1000 + number])]

    def objective(trial):
        p = suggest(trial)
        return np.mean([mape(y[b], build(p).fit(X.iloc[a], y[a]).predict(X.iloc[b])) for a, b in inner])

    study = optuna.create_study(sampler=optuna.samplers.TPESampler(seed=number))
    study.optimize(objective, n_trials=3 if QUICK else 30)
    score = lambda pipe: mape(y[validation], pipe.fit(X.iloc[train], y[train]).predict(X.iloc[validation]))  # noqa: E731
    return dict(inner=study.best_value, nested=score(build(study.best_params)), fixed=score(final_model()), params=study.best_params)


def nested():
    """Each outer fold is saved as soon as it ends, so that an interrupted run continues where it stopped."""
    parts = grouped_partitions(G, seeds=(5000, 5001))[:2 if QUICK else None]
    saved_folds = OUT / f'e32_folds{"_quick" if QUICK else ""}.json'
    data = hashlib.sha256(X.to_csv().encode() + y.tobytes()).hexdigest()        # folds of other data are not reused
    previous = json.loads(saved_folds.read_text(encoding='utf-8')) if saved_folds.exists() else {}
    folds = previous.get('folds', []) if previous.get('data') == data else []
    pending = (delayed(outer_fold)(i, a, b) for i, (a, b) in enumerate(parts) if i >= len(folds))
    for fold in Parallel(n_jobs=JOBS, return_as='generator')(pending):           # in order: the saved ones are the first
        folds.append(fold)
        saved_folds.write_text(json.dumps({'data': data, 'folds': folds}, default=float), encoding='utf-8')
        print(len(folds), {k: round(float(v), 2) for k, v in fold.items() if k != 'params'}, flush=True)
    return summarize(folds)


def summarize(folds):
    column = lambda k: np.array([f[k] for f in folds])  # noqa: E731
    difference = column('nested') - column('fixed')
    out = {'nested': column('nested').mean(), 'final_model_same_folds': column('fixed').mean(), 'difference': difference.mean(),
           'nadeau_bengio_p': corrected_t(difference)[1], 'best_inner_score': column('inner').mean(),
           'chosen_in': {name: float(np.mean([f['params'][name] for f in folds])) for name in GROUPS_OF_VARIABLES}, 'folds': folds}
    print(json.dumps({k: v for k, v in out.items() if k != 'folds'}, default=float), flush=True)
    return out


if __name__ == '__main__':
    output = {'linear': compare_linear(), 'nested': nested()}
    with open(OUT / 'e32_results.json', 'w', encoding='utf-8') as fh:
        json.dump(output, fh, indent=1, ensure_ascii=False, default=float)
    print('END E32', flush=True)
