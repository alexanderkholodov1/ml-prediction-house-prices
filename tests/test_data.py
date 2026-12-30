"""Tests of the processed dataset (the synthetic sample or, with HOUSE_PRICES_DATA, the private one) and of the predictors.

The test set is only used to check rules that say nothing about the model: that no group is on both sides and that the
cleaning rules hold in both files.
"""
import json
import re

import pandas as pd

from paths import DATA, ROOT, TEST_FILE, TRAIN_FILE

TRAIN = pd.read_csv(DATA / 'processed' / TRAIN_FILE, low_memory=False)
TEST = pd.read_csv(DATA / 'processed' / TEST_FILE, low_memory=False)
ALL = pd.concat([TRAIN, TEST], ignore_index=True)

TRACEABILITY = ['property_id', 'group_id', 'source', 'n_listings', 'listing_ids', 'extraction_date', 'price_min_usd',
                'price_max_usd', 'parking_source', 'mentions_parking', 'age_source', 'conflicts', 'listing_conflicts',
                'plausibility_flags', 'area_correction', 'has_third_pass', 'filled_from_description',
                'description_area_conflict', 'price_from_description']


def test_same_columns_in_both_files():
    assert list(TRAIN.columns) == list(TEST.columns)


def test_a_listing_belongs_to_one_property():
    assert not ALL['listing_ids'].str.split('|').explode().duplicated().any()
    assert not ALL['property_id'].duplicated().any()


def test_no_group_in_training_and_test():
    assert not set(TRAIN['group_id']) & set(TEST['group_id'])


def test_share_of_the_test_set():
    assert 0.15 <= len(TEST) / len(ALL) <= 0.25


def test_scope():
    assert ALL['property_type'].isin(['house', 'apartment']).all()
    assert ALL['sector'].isin(['cumbaya', 'tumbaco', 'puembo']).all()
    assert (ALL['price_usd'] >= 15_000).all()


def test_areas_follow_the_rules():
    for col in ['area_m2', 'area_covered_m2']:
        a = ALL[col]
        assert (a.dropna() >= 20).all(), col
        assert not (a < 15 * ALL['bedrooms'].clip(lower=1)).any(), col
        assert not ((ALL['property_type'] == 'apartment') & (a > 1000)).any(), col
    assert not ((ALL['property_type'] == 'house') & (ALL['area_covered_m2'] > 3000)).any()


def test_missing_is_not_zero():
    assert not (ALL[['bathrooms', 'area_m2', 'area_covered_m2']] == 0).any().any()


def test_no_exact_copies_in_different_groups():
    key = ['property_type', 'sector', 'price_usd', 'bedrooms', 'bathrooms', 'area_m2', 'area_covered_m2']
    copies = ALL[ALL.duplicated(key, keep=False)]
    assert (copies.groupby(key, dropna=False)['group_id'].nunique() == 1).all()


def test_no_clear_duplicates_outside_a_group():
    """Same rule as the deduplication: price ±2 %, at least one area ±5 % and ages no more than 2 years apart."""
    failures = []
    for _, block in ALL[~ALL['is_project_unit']].groupby(['property_type', 'sector', 'bedrooms', 'bathrooms']):
        rows = list(block.sort_values('price_usd').itertuples())
        for k, x in enumerate(rows):
            for y in rows[k + 1:]:
                if y.price_usd > x.price_usd * 1.02:
                    break
                if x.group_id == y.group_id or abs(x.age_years - y.age_years) > 2:
                    continue
                pairs = [(x.area_m2, y.area_m2), (x.area_covered_m2, y.area_covered_m2)]
                if any(abs(u - v) <= 0.05 * max(u, v) for u, v in pairs):          # a comparison with NaN is False
                    failures.append((x.property_id, y.property_id))
    # Tolerance: the deduplication compares listing by listing, so two merged properties can end up close without being
    # compatible with every listing of the other.
    assert len(failures) <= 0.01 * len(ALL), f'{len(failures)} pairs, e.g. {failures[:5]}'


def test_predictors_do_not_leak():
    report = json.loads((ROOT / 'notebooks' / '02_report.ipynb').read_text(encoding='utf-8'))
    code = '\n'.join(''.join(c['source']) for c in report['cells'] if c['cell_type'] == 'code')
    predictors = [name for variable in ('NUMERIC', 'CATEGORICAL')
                  for name in re.findall(r"'(\w+)'", re.search(rf'^{variable}\s*=\s*\[([^\]]*)\]', code, re.M).group(1))]
    assert predictors and set(predictors) <= set(TRAIN.columns)
    assert not set(predictors) & {*TRACEABILITY, 'price_usd'}
    assert not [p for p in predictors if 'price' in p]
