"""Tests of src/model.py: the pipeline predicts in dollars, learns only from its training homes, and is the one of the report."""
import ast
import json

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from xgboost import XGBRegressor

import model
from paths import ROOT, TEST_FILE, TRAIN_FILE

SAMPLE = ROOT / 'data' / 'sample' / 'processed'
TRAIN, TEST = (pd.read_csv(SAMPLE / name, low_memory=False) for name in (TRAIN_FILE, TEST_FILE))
SMALL = dict(n_estimators=60, max_depth=4, learning_rate=0.1, objective='reg:absoluteerror', n_jobs=1, random_state=42)


@pytest.fixture(scope='module')
def fitted():
    return model.pipeline(XGBRegressor(**SMALL), 70).fit(model.prepare(TRAIN), TRAIN['price_usd'])


def test_it_learns(fitted):
    real = TEST['price_usd']
    error = np.mean(np.abs(fitted.predict(model.prepare(TEST)) - real) / real)
    reference = np.mean(np.abs(TRAIN['price_usd'].median() - real) / real)
    assert error < 0.75 * reference


def test_it_predicts_with_missing_values(fitted):
    home = model.prepare(TEST).iloc[[0]].copy()
    home[['area_covered_m2', 'latitude', 'longitude', 'age_years', *model.KEYWORDS]] = np.nan
    assert np.isfinite(fitted.predict(home)).all() and fitted.predict(home)[0] > 10_000


def test_the_other_homes_of_the_test_set_do_not_change_a_prediction(fitted):
    X = model.prepare(TEST)
    np.testing.assert_allclose(fitted.predict(X)[:5], fitted.predict(X.iloc[:5]))


def test_every_step_learns_only_from_training():
    """Changing the homes left out, prices included, changes nothing in what the pipeline learned."""
    X, y = model.prepare(TRAIN), TRAIN['price_usd']
    inside = np.arange(len(X)) % 5 > 0
    learned = []
    for factor in (1, 50):
        X2, y2 = X.copy(), y.astype(float).copy()
        X2.loc[~inside, model.AREAS] *= factor
        y2[~inside] *= factor
        steps = clone(model.pipeline(XGBRegressor(**SMALL), 70)).fit(X2[inside], y2[inside])
        learned.append(steps.predict(X[inside]))
    np.testing.assert_array_equal(*learned)


def test_dropping_a_variable():
    pipe = model.pipeline(XGBRegressor(**SMALL), 100, drop=['neighbors_price_m2', *model.KEYWORDS]).fit(model.prepare(TRAIN), TRAIN['price_usd'])
    names = pipe.regressor_.named_steps['pre'].get_feature_names_out()
    assert not [n for n in names if 'desc_' in n or 'neighbors' in n] and any('area_covered' in n for n in names)


def report_definitions():
    """The class, the function and the constants that the report writes in full, so that it can be read without opening src/."""
    cells = json.loads((ROOT / 'notebooks' / '02_report.ipynb').read_text(encoding='utf-8'))['cells']
    wanted, body = {'NeighborsPriceM2', 'build', 'metrics', 'XGBOOST', 'FOREST', 'AREAS', 'NUMERIC', 'KEYWORDS', 'CATEGORICAL', 'NEIGHBORS_ONLY'}, []
    for cell in cells:
        if cell['cell_type'] == 'code':
            for node in ast.parse(''.join(cell['source'])).body:
                names = {getattr(node, 'name', None), *(t.id for t in getattr(node, 'targets', []) if isinstance(t, ast.Name))}
                if isinstance(node, (ast.Import, ast.ImportFrom)) and 'optuna' not in ast.unparse(node) and 'paths' not in ast.unparse(node) or names & wanted:
                    body.append(node)
    space = {'SEED': 42, 'CATEGORY_ORDER': model.CATEGORY_ORDER}
    exec(compile(ast.Module(body, []), '02_report.ipynb', 'exec'), space)
    assert wanted <= set(space)
    return space


def test_the_report_and_src_are_the_same_model():
    """The report writes the pipeline in full on purpose. This keeps both copies identical: same columns, same predictions."""
    report = report_definitions()
    assert [report[n] for n in ('AREAS', 'NUMERIC', 'KEYWORDS', 'CATEGORICAL', 'NEIGHBORS_ONLY')] == [
        model.AREAS, model.NUMERIC, model.KEYWORDS, model.CATEGORICAL, model.NEIGHBORS_ONLY]
    X, y = model.prepare(TRAIN), TRAIN['price_usd']
    theirs = report['build'](XGBRegressor(**SMALL), 70).fit(X, y)
    ours = model.pipeline(XGBRegressor(**SMALL), 70).fit(X, y)
    a, b = theirs.regressor_.named_steps, ours.regressor_.named_steps
    np.testing.assert_allclose(a['prepare'].transform(a['neighbors'].transform(X)), b['pre'].transform(b['neighbors'].transform(X)))
    np.testing.assert_allclose(theirs.predict(model.prepare(TEST)), ours.predict(model.prepare(TEST)))


def test_the_report_uses_the_published_parameters():
    published = json.loads((ROOT / 'results' / 'final_config_2026-12-10.json').read_text(encoding='utf-8'))['final']['XGBoost']
    used = report_definitions()['XGBOOST'].get_params()
    for name, value in published.items():
        if name != 'percentile':
            assert used[name] == (value if isinstance(value, str) else pytest.approx(value, rel=1e-3)), name
