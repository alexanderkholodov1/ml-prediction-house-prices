"""Tests of src/cleaning.py: each rule on small cases, and the whole chain on the synthetic sample."""
import numpy as np
import pandas as pd
import pytest

import cleaning
from paths import ROOT, TEST_FILE, TRAIN_FILE

SAMPLE = ROOT / 'data' / 'sample'


def clean(folder):
    """The steps of notebooks/01_cleaning.ipynb, in the same order."""
    log = cleaning.Log()
    cards, details, units, third = cleaning.read_raw(folder)
    df = cleaning.add_details(cleaning.filter_listings(cards, details, units, third, log))
    df = cleaning.filter_scope(cleaning.fix_areas(df)[0], third, log)
    homes, twins = cleaning.deduplicate(df, log)
    homes = cleaning.add_groups(cleaning.flag_contradictions(homes), twins)
    homes, _, flags = cleaning.add_third_pass(homes, third)
    return cleaning.final_columns(homes, flags), log


def test_the_sample_is_what_the_cleaning_produces():
    """The committed training and test sets come out of the committed raw tables, value by value."""
    final, log = clean(SAMPLE / 'raw' / 'portal_a')
    in_test = cleaning.split_test(final)
    for part, name in ((final[~in_test], TRAIN_FILE), (final[in_test], TEST_FILE)):
        assert part.to_csv(index=False, lineterminator='\n') == (SAMPLE / 'processed' / name).read_text(encoding='utf-8'), name
    removed = {step['step'].split('.')[0]: -step['change'] for step in log.steps}
    assert all(removed[step] > 0 for step in ('2', '5', '7', '8b', '8c', '8d', '8e', '9')), 'a rule has no case in the sample'


def area_row(**values):
    return pd.DataFrame([{'property_type': 'apartment', 'bedrooms': 2, 'area_m2': np.nan, 'area_covered_m2': np.nan, **values}])


@pytest.mark.parametrize('kind, bedrooms, total, covered, fixed_total, fixed_covered', [
    ('apartment', 3, 17885, 17885, 178.85, 178.85),         # 178,85 m² published as 17 885
    ('house', 3, 250000, 900, 2500, 900),                   # the land lost its decimal separator
    ('house', 3, 900, 250, 900, 250),                       # nothing to correct
    ('house', 4, 12000, 300, 12000, 300),                   # a country estate: large, but possible
    ('apartment', 3, 30, 30, np.nan, np.nan),               # too small for three bedrooms: there is nothing to recover
    ('apartment', 1, 9_999_999, 60, np.nan, 60),            # no division gives a possible area
])
def test_areas(kind, bedrooms, total, covered, fixed_total, fixed_covered):
    df, _ = cleaning.fix_areas(area_row(property_type=kind, bedrooms=bedrooms, area_m2=float(total), area_covered_m2=float(covered)))
    np.testing.assert_allclose(df[['area_m2', 'area_covered_m2']].iloc[0].astype(float), [fixed_total, fixed_covered])


def test_the_price_never_corrects_an_area():
    row = area_row(area_m2=17885.0, area_covered_m2=17885.0)
    results = [cleaning.fix_areas(row.assign(price_usd=price))[0]['area_m2'].iloc[0] for price in (50_000, 5_000_000)]
    assert results[0] == results[1]


def listing(**values):
    return pd.Series({'is_project_unit': False, 'project_listing_id': None, 'bathrooms': 2, 'year': 2020, 'price_usd': 200_000,
                      'area_m2': 100.0, 'area_covered_m2': 90.0, **values})


@pytest.mark.parametrize('other, same', [
    ({}, True),
    ({'price_usd': 203_000}, True),                                  # 1.5 % apart
    ({'price_usd': 210_000}, False),
    ({'area_m2': 104.0, 'area_covered_m2': np.nan}, True),           # one area is enough
    ({'area_m2': 130.0, 'area_covered_m2': 120.0}, False),
    ({'bathrooms': 3}, False),
    ({'year': 2015}, False),
    ({'year': np.nan}, True),                                        # a missing value contradicts nothing
])
def test_same_property(other, same):
    assert cleaning.same_property(listing(), listing(**other)) == same


def test_two_units_of_a_project_are_two_homes():
    unit = {'is_project_unit': True, 'project_listing_id': 'p1'}
    assert not cleaning.same_property(listing(**unit), listing(**unit))


@pytest.mark.parametrize('label, sector', [('Cumbayá, Quito', 'cumbaya'), ('PUEMBO', 'puembo'), ('Quito', None), ('Cumbayá - Tumbaco', None)])
def test_sector(label, sector):
    assert cleaning.sector_of(label) == sector


def homes(n=60):
    """Groups of one, two and three homes."""
    return pd.DataFrame({'listing_ids': [f'portal_a:{i}' for i in range(n)], 'group_id': [f'g{(i * i) % 31}' for i in range(n)]})


def test_the_split_keeps_groups_together():
    df = homes()
    test = cleaning.split_test(df)
    assert 0 < test.sum() < len(df)
    assert (test.groupby(df['group_id']).nunique() == 1).all()


@pytest.mark.parametrize('known', [60, 40])              # with 40, some groups are new
def test_the_split_respects_the_previous_one(known):
    df = homes()
    previous = pd.DataFrame({'listing_id': df['listing_ids'], 'side': ['test' if i % 3 == 0 else 'train' for i in range(len(df))]})[:known]
    test = cleaning.split_test(df, previous)
    train_before, test_before = (set(df['group_id'][:known][previous['side'] == side]) for side in ('train', 'test'))
    assert not set(df.loc[test, 'group_id']) & train_before, 'a home already used to decide reached the test set'
    assert test[df['group_id'].isin(test_before - train_before)].all(), 'what was only in the previous test set stays there'
