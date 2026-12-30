"""The figures written in the README, the model card and the report are the ones saved in results/."""
import csv
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def result(name):
    return json.loads((ROOT / 'results' / name).read_text(encoding='utf-8'))


def flat(text):
    """One line with plain spaces, so that line breaks and non-breaking spaces do not matter."""
    return ' '.join(text.replace('\xa0', ' ').split())


def usd(value):
    return f'{round(value):,}'.replace(',', ' ')


README = flat((ROOT / 'README.md').read_text(encoding='utf-8'))
MODEL_CARD = flat((ROOT / 'docs' / 'model_card.md').read_text(encoding='utf-8'))
NOTEBOOK = json.loads((ROOT / 'notebooks' / '02_report.ipynb').read_text(encoding='utf-8'))
REPORT_TEXT = flat(' '.join(''.join(c['source']) for c in NOTEBOOK['cells'] if c['cell_type'] == 'markdown'))

REPORT = result('report.json')
E31, E32 = result('e31_results.json')['variants'], result('e32_results.json')
FACTOR_CURVE = result('e31_results.json')['factor_curve']
E21 = {name: row['mape'] for name, row in result('e21_results.json')['results'].items()}
E22 = {name: sum(row['mape']) / len(row['mape']) for name, row in result('e22_results.json')['per_partition'].items()}
STEPS = result('cleaning_log_2026-12-10.json')['steps']

TEST, BASELINE = REPORT['test']['XGBoost · test'], REPORT['test']['Baseline · test']
XGB, FOREST = REPORT['cross_validation']['XGBoost'], REPORT['cross_validation']['Random Forest']
AGAINST = REPORT['xgboost_against_random_forest']['MAPE (%)']
SIMILAR = REPORT['similar_homes_histogram']['median']


def errors(*names):
    return '; '.join(f'{E21[name]:.1f} %' for name in names)


def in_readme():
    linear = E32['linear']['linear model of the median']
    return {
        'test result': f'On {REPORT["homes"]["test"]} unseen homes the mean error is {TEST["MAPE (%)"]:.1f} %, '
                       f'against {BASELINE["MAPE (%)"]:.1f} % for always answering the median price',
        'E21, linear': f'| {errors("Linear Ridge", "Ridge degree 2")} |',
        'E21, neighbors': f'| {errors("KNN (k = 10, by distance)")} |',
        'E21, kernels': f'| {errors("SVR (RBF)", "Gaussian process (Matérn)")} |',
        'E21, bagging': f'| {errors("Random Forest", "Extra Trees")} |',
        'E21, boosting': f'| **{errors("XGBoost")}**; {errors("LightGBM", "CatBoost", "HGB (control, E20)")} |',
        'E21, networks': f'| {errors("PyTorch neural network (L1, dropout, 5 seeds)", "sklearn neural network (MLP, backpropagation)")} |',
        'E21, best combination': f'| {best_combination():.1f} % at best |',
        'gain over the linear model': f'real but small, {linear["difference"]:.1f} point',
        'similar homes': f'differ by a median of about {SIMILAR:.0f} %',
        'comparison': f'in {AGAINST["partitions where XGBoost wins"]} of the 100 partitions '
                      f'({XGB["MAPE (%)"]:.1f} % against {FOREST["MAPE (%)"]:.1f} %)',
    }


def best_combination():
    return min(mape for name, mape in E21.items() if name.startswith(('Mean of', 'Stacking', 'XGBoost · tuned +')))


def test_one_model_instead_of_three():
    """The README says that averaging three models was not worth it: the gain is below the rule of 0.3 points."""
    assert 0 < E22['XGBoost · tuned'] - E22['Mean of the 3 best tuned'] < 0.3


def in_model_card():
    low, high = (row['MAPE (%)'] for row in REPORT['test_interval95'].values())
    final, without = E31['final model'], E31['without the covered area']
    coverage = REPORT['test_coverage_by_predicted_quartile']
    gain = FACTOR_CURVE['1.0'] - FACTOR_CURVE['0.96']
    return {
        'MAE': f'| USD {usd(TEST["MAE (USD)"])} |',
        '95 % interval': f'(95 % interval {low:.0f} to {high:.0f} %)',
        'covered area': f'covered area, the error rises by {without["mape"] - final["mape"]:.1f} points',
        'R²': f'| R² | {TEST["R²"]:.2f} |',
        'median error': f'| Median error | below {REPORT["test_median_error"]:.0f} % |',
        'test against validation': f'({TEST["MAPE (%)"]:.1f} %) is above the one estimated in validation ({XGB["MAPE (%)"]:.1f} %',
        'nested cross-validation': f'optimism at about {E32["nested"]["difference"]:.1f} points',
        'coverage': f'contains the real price | {REPORT["test_coverage"]:.0f} % of the homes',
        'coverage of expensive homes': f'the price of only {coverage["4"]:.0f} % of the test homes',
        'predicting low': f'by 0.96 would lower it by {gain:.1f} points',
    }


def test_sample_sizes():
    train, test = (sum(1 for _ in csv.DictReader(open(ROOT / 'data' / 'sample' / 'processed' / f'{part}_2026-12-10.csv',
                                                      encoding='utf-8', newline=''))) for part in ('train', 'test'))
    dictionary = flat((ROOT / 'docs' / 'data_dictionary.md').read_text(encoding='utf-8'))
    assert f'of {train + test} invented homes' in README
    assert f'sample, {train} and {test}.' in dictionary


def in_report():
    return {
        'test result': f'MAPE of {TEST["MAPE (%)"]:.1f} %, MAE of USD {usd(TEST["MAE (USD)"])}, '
                       f'RMSE of USD {usd(TEST["RMSE (USD)"])} and R² of {TEST["R²"]:.2f}',
        'baseline': f'{BASELINE["MAPE (%)"]:.1f} % for the median price',
        'comparison': f'MAPE {XGB["MAPE (%)"]:.1f} % against {FOREST["MAPE (%)"]:.1f} %; it wins in '
                      f'{AGAINST["partitions where XGBoost wins"]} of 100 partitions',
        'similar homes': f'differ by a **median of {SIMILAR:.0f} %**',
    }


@pytest.mark.parametrize('name, text', in_readme().items(), ids=list(in_readme()))
def test_readme(name, text):
    assert text in README, f'{name}: results/ say "{text}"'


@pytest.mark.parametrize('name, text', in_report().items(), ids=list(in_report()))
def test_report(name, text):
    assert text in REPORT_TEXT, f'{name}: results/ say "{text}"'


@pytest.mark.parametrize('name, text', in_model_card().items(), ids=list(in_model_card()))
def test_model_card(name, text):
    assert text in MODEL_CARD, f'{name}: results/ say "{text}"'
