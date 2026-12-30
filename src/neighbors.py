"""Price per m² of the geographic neighbors as a step of a scikit-learn pipeline.

For each home, the median log(price/m²) of its k nearest neighbors on the map, taken only from the training data the step
was fitted on. It never uses the price of the home being predicted:
- `fit_transform` (what the pipeline does when training) leaves out the home itself and its group (`group_id`);
- `transform` (validation or test) looks for neighbors only among the training homes.
It is what an appraiser does with comparables.

Input: a DataFrame with `latitude`, `longitude`, the reference area (`area_covered_m2`, or `area_m2` if missing) and the
group column. Output: the same DataFrame without the group column and with `neighbors_price_m2` added (NaN if the home
has no coordinates; the imputer of the pipeline fills it).
"""
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.neighbors import BallTree


class NeighborsPriceM2(BaseEstimator, TransformerMixin):
    def __init__(self, k=10, group='group_id', log_target=True):
        self.k = k
        self.group = group
        self.log_target = log_target  # y arrives as log(price), as in the rest of the project

    @staticmethod
    def _ref(X):
        return X['area_covered_m2'].fillna(X['area_m2']).to_numpy(float)

    def fit(self, X, y):
        price = np.exp(np.asarray(y, float)) if self.log_target else np.asarray(y, float)
        ref = self._ref(X)
        lat = X[['latitude', 'longitude']].to_numpy(float)
        ok = ~np.isnan(lat[:, 0]) & ~np.isnan(ref) & (ref > 0)
        self.coord_ = lat[ok]
        self.ppm_ = np.log(price[ok] / ref[ok])
        self.groups_ = X[self.group].astype(str).to_numpy()[ok]
        self.tree_ = BallTree(np.radians(self.coord_), metric='haversine')
        return self

    def _medians(self, X, exclude_group):
        lat = X[['latitude', 'longitude']].to_numpy(float)
        groups = X[self.group].astype(str).to_numpy()
        out = np.full(len(X), np.nan)
        ok = np.flatnonzero(~np.isnan(lat[:, 0]))
        if len(ok) and len(self.ppm_) > self.k:
            # k + 8 are always requested (when predicting too): homes at the same point produce ties, and which ones
            # get in depends on how many are requested. This way the result is identical to E21 and E22.
            # Known limit: in training, a home in a large project can be left with fewer than k neighbors, or none (the
            # imputer fills it). Asking for enough candidates changes the error by 0.05 points (experiment E32).
            _, neighbors = self.tree_.query(np.radians(lat[ok]), k=min(self.k + 8, len(self.ppm_)))
            for row, vs in zip(ok, neighbors):
                cand = [v for v in vs if not (exclude_group and self.groups_[v] == groups[row])][:self.k]
                out[row] = np.median(self.ppm_[cand]) if cand else np.nan
        return out

    def _output(self, X, values):
        return X.drop(columns=[self.group]).assign(neighbors_price_m2=values)

    def transform(self, X):
        return self._output(X, self._medians(X, exclude_group=False))

    def fit_transform(self, X, y=None, **kw):
        # In training, each home is described by its neighbors without itself or its group: otherwise the variable would
        # contain its own price and the model would learn to copy it.
        self.fit(X, y)
        return self._output(X, self._medians(X, exclude_group=True))

    def get_feature_names_out(self, input_features=None):
        return np.array([c for c in input_features if c != self.group] + ['neighbors_price_m2'])
