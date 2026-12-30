"""The candidate models of E21 and the variables they receive. E21, E22, E23, E24 and E27 use them.

Nothing here opens a file or keeps a state: every function receives the homes in a `Homes` object, so an experiment that
adds homes of another source builds another `Homes` and calls the same functions.
"""
import sys

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor, make_column_selector
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.neighbors import BallTree, KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, StandardScaler
from sklearn.svm import SVR

from paths import CATEGORY_ORDER

SEED = 42
QUICK = 'quick' in sys.argv

# Variables adopted in E20: control of 7 + bedrooms and parking spaces + keywords (without the 3 rare ones: wood
# floor, renovated, needs renovation) + price per m² of 10 neighbors.
BASE = ['area_m2', 'area_covered_m2', 'bathrooms', 'age_years', 'is_project_unit', 'bedrooms', 'parking_spaces']
RARE = ['desc_wood_floor', 'desc_renovated', 'desc_needs_renovation']
CAT = ['sector', 'property_type']
LOG = ['area_m2', 'area_covered_m2']


class Homes:
    """A table of homes and the arrays the models need. With `no_price`, no variable is computed from the price of other
    homes: location enters as latitude and longitude instead of the neighbors' price per m²."""

    def __init__(self, df, no_price=False):
        self.df = df
        self.y = df.price_usd.to_numpy(float)
        self.log_y = np.log(self.y)
        self.groups = df.group_id.astype(str).to_numpy()
        self.area = df.area_covered_m2.fillna(df.area_m2).to_numpy(float)
        self.coords = df[['latitude', 'longitude']].to_numpy(float)
        self.type = df.property_type.astype(str).to_numpy()
        self.keywords = [c for c in df if c.startswith('desc_') and c != 'desc_length' and c not in RARE]
        self.coordinates = ['latitude', 'longitude'] if no_price else []
        self.k_default = [] if no_price else [10]


# ---------------------------------------------------------------- variables
def neighbors(data, tr, te, k=10, same_type=False):
    """Median log(price/m²) of the k geographic neighbors in the training part of the fold, without the home's own group."""
    out = np.full(len(data.df), np.nan)
    ppm = np.log(data.y / data.area)
    for t in (np.unique(data.type) if same_type else [None]):
        sel = (data.type == t) if t is not None else np.ones(len(data.df), bool)
        base = tr[sel[tr] & ~np.isnan(data.coords[tr, 0]) & ~np.isnan(data.area[tr])]
        if len(base) <= k:
            continue
        tree = BallTree(np.radians(data.coords[base]), metric='haversine')
        for idx in (tr, te):
            ok = idx[sel[idx] & ~np.isnan(data.coords[idx, 0])]
            if not len(ok):
                continue
            _, v = tree.query(np.radians(data.coords[ok]), k=min(k + 8, len(base)))
            for row, vs in zip(ok, v):
                cand = [b for b in base[vs] if data.groups[b] != data.groups[row]][:k]
                out[row] = np.median(ppm[cand]) if cand else np.nan
    return out


def matrix(data, tr, te, cfg):
    cols = list(dict.fromkeys(BASE + data.keywords + data.coordinates + list(cfg.get('more', []))))
    X = data.df[cols + CAT].copy()
    X[cols] = X[cols].astype(float)
    for c in LOG:
        X[c] = np.log1p(X[c])
    if cfg.get('ratios'):
        bedrooms = data.df.bedrooms.where(data.df.bedrooms > 0)
        X['m2_per_bedroom'] = np.log(data.area / bedrooms)
        X['bathrooms_per_bedroom'] = data.df.bathrooms / bedrooms
    for k in cfg.get('k', data.k_default):
        X[f'neighbors_{k}'] = neighbors(data, tr, te, k)
    if cfg.get('k_type'):
        X['neighbors_same_type'] = neighbors(data, tr, te, cfg['k_type'], True)
    return X


def pre(scale=False, poly=False):
    num = [('imp', SimpleImputer(strategy='median', add_indicator=True))] + ([('scl', StandardScaler())] if scale else [])
    ct = ColumnTransformer([('num', Pipeline(num), make_column_selector(dtype_include=np.number)),
                            ('cat', OneHotEncoder(categories=CATEGORY_ORDER, handle_unknown='ignore', min_frequency=5, sparse_output=False), CAT)])
    steps = [('pre', ct)]
    if poly:
        steps += [('poly', PolynomialFeatures(2, include_bias=False)), ('scl2', StandardScaler())]
    return steps


def model(est, scale=False, poly=False):
    return Pipeline(pre(scale, poly) + [('m', est)])


# ---------------------------------------------------------------- PyTorch neural network (backpropagation)
class TorchNet(BaseEstimator, RegressorMixin):
    """Multilayer perceptron trained by backpropagation (AdamW), L1 or Huber loss on log(price), dropout,
    early stopping on 10 % of the training data and the mean of several seeds. Trains on the GPU if there is one;
    otherwise on the CPU."""

    def __init__(self, layers=(128, 64), dropout=0.1, lr=1e-3, wd=1e-4, epochs=600, patience=50, loss_name='l1',
                 seeds=5, batch=64):
        self.layers, self.dropout, self.lr, self.wd = layers, dropout, lr, wd
        self.epochs, self.patience, self.loss_name, self.seeds, self.batch = epochs, patience, loss_name, seeds, batch

    def _net(self, n):
        import torch.nn as nn
        parts, a = [], n
        for c in self.layers:
            parts += [nn.Linear(a, c), nn.ReLU(), nn.Dropout(self.dropout)]
            a = c
        return nn.Sequential(*parts, nn.Linear(a, 1))

    def fit(self, X, t):
        import torch
        torch.set_num_threads(1)
        dev = 'cuda' if torch.cuda.is_available() else 'cpu'
        X = np.asarray(X, np.float32)
        self.mu_, self.sd_ = float(np.mean(t)), float(np.std(t))
        z = ((np.asarray(t) - self.mu_) / self.sd_).astype(np.float32)
        self.nets_ = []
        for s in range(self.seeds):
            torch.manual_seed(SEED + s)
            rng = np.random.default_rng(SEED + s)
            order = rng.permutation(len(X))
            nv = max(1, len(X) // 10)
            va, fit_idx = order[:nv], order[nv:]
            Xe, ze = torch.tensor(X[fit_idx], device=dev), torch.tensor(z[fit_idx], device=dev)
            Xv, zv = torch.tensor(X[va], device=dev), torch.tensor(z[va], device=dev)
            net = self._net(X.shape[1]).to(dev)
            opt = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=self.wd)
            fp = torch.nn.L1Loss() if self.loss_name == 'l1' else torch.nn.HuberLoss(delta=0.5)
            best, state, stale = np.inf, None, 0
            for _ in range(self.epochs):
                net.train()
                for i in range(0, len(fit_idx), self.batch):
                    b = slice(i, i + self.batch)
                    opt.zero_grad()
                    loss_name = fp(net(Xe[b]).squeeze(1), ze[b])
                    loss_name.backward()
                    opt.step()
                perm = torch.randperm(len(fit_idx), device=dev)
                Xe, ze = Xe[perm], ze[perm]
                net.eval()
                with torch.no_grad():
                    v = float(torch.nn.functional.l1_loss(net(Xv).squeeze(1), zv))
                if v < best - 1e-4:
                    best, state, stale = v, {k: w.clone() for k, w in net.state_dict().items()}, 0
                else:
                    stale += 1
                    if stale >= self.patience:
                        break
            net.load_state_dict(state)
            net.eval()
            self.nets_.append(net.cpu())  # predicts on the CPU: there are few rows
        return self

    def predict(self, X):
        import torch
        X = torch.tensor(np.asarray(X, np.float32))
        with torch.no_grad():
            p = np.mean([r(X).squeeze(1).numpy() for r in self.nets_], axis=0)
        return p * self.sd_ + self.mu_


# ---------------------------------------------------------------- model catalogue
def hgb(**kw):
    base = dict(loss='absolute_error', learning_rate=0.05, max_iter=500, min_samples_leaf=10, random_state=SEED)
    return model(HistGradientBoostingRegressor(**{**base, **kw}))


def xgb(**kw):
    from xgboost import XGBRegressor
    base = dict(n_estimators=800, learning_rate=0.03, max_depth=5, subsample=0.8, colsample_bytree=0.8,
                objective='reg:absoluteerror', n_jobs=1, random_state=SEED)
    return model(XGBRegressor(**{**base, **kw}))


def lgbm(**kw):
    from lightgbm import LGBMRegressor
    base = dict(n_estimators=800, learning_rate=0.03, num_leaves=15, min_child_samples=10, subsample=0.8,
                subsample_freq=1, colsample_bytree=0.8, objective='l1', n_jobs=1, verbose=-1, random_state=SEED)
    return model(LGBMRegressor(**{**base, **kw}))


def cat(**kw):
    from catboost import CatBoostRegressor
    base = dict(iterations=1500, learning_rate=0.03, depth=6, loss_function='RMSE', thread_count=1, verbose=0, allow_writing_files=False,
                random_seed=SEED)
    return model(CatBoostRegressor(**{**base, **kw}))


def rf(**kw):
    base = dict(n_estimators=500, max_features=0.5, min_samples_leaf=2, n_jobs=1, random_state=SEED)
    return model(RandomForestRegressor(**{**base, **kw}))


def et(**kw):
    base = dict(n_estimators=500, max_features=0.5, min_samples_leaf=2, n_jobs=1, random_state=SEED)
    return model(ExtraTreesRegressor(**{**base, **kw}))


def svr(**kw):
    return model(SVR(**{**dict(C=3.0, epsilon=0.05, gamma='scale'), **kw}), scale=True)


def mlp(**kw):
    base = dict(hidden_layer_sizes=(64, 32), alpha=1e-3, learning_rate_init=1e-3, max_iter=2000, early_stopping=True,
                n_iter_no_change=30, random_state=SEED)
    # The target is standardized: otherwise the sklearn network starts far from log(price) ≈ 13 and may diverge.
    return model(TransformedTargetRegressor(MLPRegressor(**{**base, **kw}), transformer=StandardScaler()), scale=True)


def net(**kw):
    return model(TorchNet(**({'seeds': 2, 'epochs': 60} if QUICK else {}) | kw), scale=True)


FAMILIES = {
    'HGB (control, E20)': (hgb, {}),
    'Linear Ridge': (lambda: model(RidgeCV(alphas=np.logspace(-2, 4, 30)), scale=True), {}),
    'Ridge degree 2': (lambda: model(RidgeCV(alphas=np.logspace(-1, 5, 30)), scale=True, poly=True), {}),
    'KNN (k = 10, by distance)': (lambda: model(KNeighborsRegressor(10, weights='distance'), scale=True), {}),
    'SVR (RBF)': (svr, {}),
    'Gaussian process (Matérn)': (lambda: model(GaussianProcessRegressor(
        ConstantKernel() * Matern(length_scale=3.0, nu=2.5) + WhiteKernel(0.05), normalize_y=True,
        random_state=SEED), scale=True), {}),
    'Random Forest': (rf, {}),
    'Extra Trees': (et, {}),
    'XGBoost': (xgb, {}),
    'LightGBM': (lgbm, {}),
    'CatBoost': (cat, {}),
    'sklearn neural network (MLP, backpropagation)': (mlp, {}),
    'PyTorch neural network (L1, dropout, 5 seeds)': (net, {}),
}


# ---------------------------------------------------------------- one partition
def one_fold(data, tr, te, make_model, cfg):
    """Fits on `tr` and returns the predicted log(price) on `te`."""
    X = matrix(data, tr, te, cfg)
    if cfg.get('ppm'):  # target: log(price per m²); log(area) is added back when predicting
        ref = data.area.copy()
        med = pd.Series(data.area[tr]).groupby(data.type[tr]).median()
        missing = np.isnan(ref)
        ref[missing] = pd.Series(data.type[missing]).map(med).to_numpy()
        off = np.log(ref)
    else:
        off = np.zeros(len(data.df))
    t = data.log_y - off
    train_idx = tr
    if cfg.get('no_outliers'):  # training only: price/m² more than 4 MAD away from the median of its type
        s = pd.Series(np.log(data.y[tr] / data.area[tr]))
        g = pd.Series(data.type[tr])
        med = s.groupby(g).transform('median')
        mad = (s - med).abs().groupby(g).transform('median') * 1.4826
        train_idx = tr[(((s - med).abs() <= 4 * mad) | s.isna()).to_numpy()]
    m = make_model()
    kw = {}
    if cfg.get('weighted'):
        w = 1 / np.sqrt(data.y[train_idx])
        kw['m__sample_weight'] = w / w.mean()
    m.fit(X.iloc[train_idx], t[train_idx], **kw)
    return te, m.predict(X.iloc[te]) + off[te]
