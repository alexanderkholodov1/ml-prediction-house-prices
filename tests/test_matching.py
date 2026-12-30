"""Tests of src/matching.py: homes are recognized across versions by their listings, never by the number of their group."""

import numpy as np
import pandas as pd

from matching import copies, shared_listings, without_copies

HOMES = pd.DataFrame({'group_id': ['g1', 'g2'], 'listing_ids': ['a:1|a:2', 'a:3'], 'sector': ['tumbaco', 'cumbaya'],
                      'property_type': ['house', 'house'], 'bedrooms': [3, 3], 'bathrooms': [2, 3],
                      'price_usd': [200_000.0, 300_000.0], 'area_m2': [500.0, 400.0], 'area_covered_m2': [180.0, 250.0]})
OTHERS = pd.DataFrame({'group_id': ['g1', 'g7', 'g8'], 'listing_ids': ['b:9', 'b:5|a:3', 'b:6'],
                       'sector': ['puembo', 'cumbaya', 'tumbaco'], 'property_type': ['house'] * 3, 'bedrooms': [4, 3, 3],
                       'bathrooms': [2, 3, np.nan], 'price_usd': [500_000.0, 450_000.0, 202_000.0],
                       'area_m2': [900.0, 700.0, 182.0], 'area_covered_m2': [np.nan] * 3})


def test_shared_listings():
    assert shared_listings(OTHERS, HOMES) == [(1, 1)]


def test_copies():
    # The first has the number of another home, and is not a copy; the second shares a listing; the third looks alike.
    assert copies(OTHERS, HOMES) == [set(), {'g2'}, {'g1'}]


def test_copies_leave_training():
    assert without_copies(copies(OTHERS, HOMES), ['g1']).tolist() == [True, True, False]
