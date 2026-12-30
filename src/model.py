"""Pipeline of the final model, used by `experiments/e25_final_model.py` and the later experiments.

A single scikit-learn object does everything, fitted only on the training data it receives:
  log(price) as the target (TransformedTargetRegressor: predicts and reports in USD)
  └── Pipeline
      1. neighbors · NeighborsPriceM2: price per m² of the 10 training neighbors (src/neighbors.py)
      2. pre       · log(1 + area), median imputation with a missing indicator, one-hot of sector and type
      3. filter    · SelectPercentile(f_regression): filter-type feature selection; the percentage is tuned
      4. model     · XGBoost or Random Forest
The variables are those adopted in E20 (docs/experiments.md): the control of 7, bedrooms and parking spaces, the
description keywords and the neighbors' price per m². Latitude, longitude and `group_id` come in only to compute the
neighbors; they are not predictors.
"""
import numpy as np
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.feature_selection import SelectPercentile, f_regression
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder

from neighbors import NeighborsPriceM2
from paths import CATEGORY_ORDER

AREAS = ['area_m2', 'area_covered_m2']
NUMERIC = ['bathrooms', 'age_years', 'is_project_unit', 'bedrooms', 'parking_spaces']
KEYWORDS = ['desc_pool', 'desc_garden', 'desc_bbq', 'desc_view', 'desc_gated', 'desc_security',
            'desc_gym', 'desc_terrace', 'desc_study', 'desc_fireplace', 'desc_spa', 'desc_service_room',
            'desc_stone_finish', 'desc_luxury']
CATEGORICAL = ['sector', 'property_type']
NEIGHBORS_ONLY = ['latitude', 'longitude', 'group_id']
INPUTS = AREAS + NUMERIC + KEYWORDS + CATEGORICAL + NEIGHBORS_ONLY


def prepare(df):
    """The columns the pipeline receives, with their types."""
    X = df[INPUTS].copy()
    X['is_project_unit'] = X['is_project_unit'].astype(float)
    X['group_id'] = X['group_id'].astype(str)
    return X


def pipeline(estimator, percentile=100, k_neighbors=10, drop=()):
    """`drop`: input variables to leave out (`neighbors_price_m2` included), to measure what each one contributes."""
    keep = lambda columns: [c for c in columns if c not in drop]  # noqa: E731
    pre = ColumnTransformer([
        ('areas', Pipeline([('log', FunctionTransformer(np.log1p, feature_names_out='one-to-one')),
                            ('imp', SimpleImputer(strategy='median', add_indicator=True))]), keep(AREAS)),
        ('num', SimpleImputer(strategy='median', add_indicator=True), keep(NUMERIC + KEYWORDS + ['neighbors_price_m2'])),
        ('cat', OneHotEncoder(categories=CATEGORY_ORDER, handle_unknown='ignore', min_frequency=5, sparse_output=False), CATEGORICAL),
    ])  # latitude and longitude are left out (remainder='drop'): they only served the neighbors
    steps = Pipeline([('neighbors', NeighborsPriceM2(k=k_neighbors)), ('pre', pre),
                      ('filter', SelectPercentile(f_regression, percentile=percentile)), ('model', estimator)])
    return TransformedTargetRegressor(regressor=steps, func=np.log, inverse_func=np.exp, check_inverse=False)
