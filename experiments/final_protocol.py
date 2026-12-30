"""What E25 and E26 share: the training homes, the partitions, the two techniques with their search spaces, and how one
partition is measured. With `quick` as an argument everything is smaller, to check the code.
"""
import os
import sys

import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
import model  # noqa: E402
from evaluation import JOBS, grouped_partitions, metrics  # noqa: E402
from paths import DATA, TRAIN_FILE  # noqa: E402

SEED = 42
QUICK = 'quick' in sys.argv
df = pd.read_csv(DATA / 'processed' / TRAIN_FILE)
if QUICK:
    df = df.sample(400, random_state=SEED).reset_index(drop=True)
X = model.prepare(df)
y = df['price_usd'].to_numpy(float)
G = X['group_id'].to_numpy()
P_OPT = grouped_partitions(G, 5, range(1000, 1001 if QUICK else 1002))              # the search
P_CMP = grouped_partitions(G, 10, range(SEED, SEED + (2 if QUICK else 10)))         # the comparison


def xgb(p):
    return XGBRegressor(n_estimators=p['n_estimators'], learning_rate=p['learning_rate'], max_depth=p['max_depth'],
                        min_child_weight=p['min_child_weight'], subsample=p['subsample'],
                        colsample_bytree=p['colsample_bytree'], reg_lambda=p['reg_lambda'], objective=p['objective'],
                        n_jobs=1, random_state=SEED)


def rf(p):
    return RandomForestRegressor(n_estimators=500, max_features=p['max_features'], min_samples_leaf=p['min_samples_leaf'],
                                 max_depth=p['max_depth'], n_jobs=1, random_state=SEED)


SPACES = {
    'XGBoost': (xgb, lambda t: dict(
        percentile=t.suggest_int('percentile', 20, 100, step=10),
        n_estimators=t.suggest_int('n_estimators', 200, 1500, step=100),
        learning_rate=t.suggest_float('learning_rate', 0.01, 0.2, log=True),
        max_depth=t.suggest_int('max_depth', 2, 8),
        min_child_weight=t.suggest_float('min_child_weight', 1, 20, log=True),
        subsample=t.suggest_float('subsample', 0.5, 1.0),
        colsample_bytree=t.suggest_float('colsample_bytree', 0.3, 1.0),
        reg_lambda=t.suggest_float('reg_lambda', 1e-3, 30, log=True),
        objective=t.suggest_categorical('objective', ['reg:absoluteerror', 'reg:squarederror'])), 6 if QUICK else 60),
    'Random Forest': (rf, lambda t: dict(
        percentile=t.suggest_int('percentile', 20, 100, step=10),
        max_features=t.suggest_float('max_features', 0.15, 1.0),
        min_samples_leaf=t.suggest_int('min_samples_leaf', 1, 10),
        max_depth=t.suggest_categorical('max_depth', [None, 8, 12, 16, 24])), 6 if QUICK else 40),
}


def make(name, p):
    factory = SPACES[name][0]
    return model.pipeline(factory(p), percentile=p['percentile'])


def fold(name, p, tr, te):
    m = make(name, p).fit(X.iloc[tr], y[tr])
    return metrics(y[te], m.predict(X.iloc[te]))
