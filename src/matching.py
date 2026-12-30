"""The same home in two versions of the dataset, or in two portals.

`property_id` and `group_id` are running numbers assigned again in every version: the same number in two versions names two
unrelated homes. Across versions, a home is recognized by its listings or, between portals, by its features.
"""
import numpy as np
import pandas as pd

TOL_PRICE, TOL_AREA = 0.02, 0.05          # those of the cleaning (src/cleaning.py)


def shared_listings(a, b):
    """Positions (i, j) of the homes of `a` and `b` that have at least one listing in common."""
    where = {listing: j for j, ids in enumerate(b['listing_ids']) for listing in str(ids).split('|')}
    return sorted({(i, where[listing]) for i, ids in enumerate(a['listing_ids']) for listing in str(ids).split('|')
                   if listing in where})


def copies(others, homes):
    """For each row of `others`, the set of `group_id` of `homes` that may be the same home: they share a listing, or have
    the same sector, type, bedrooms and bathrooms (if known), a price within 2 % and some area within 5 %."""
    groups = homes['group_id'].astype(str).to_numpy()
    found = [set() for _ in range(len(others))]
    for i, j in shared_listings(others, homes):
        found[i].add(groups[j])
    total, covered = homes['area_m2'], homes['area_covered_m2']
    for i, o in enumerate(others.itertuples()):
        alike = ((homes['sector'] == o.sector) & (homes['property_type'] == o.property_type)
                 & (homes['bedrooms'] == o.bedrooms) & ((homes['bathrooms'] == o.bathrooms) | pd.isna(o.bathrooms))
                 & ((homes['price_usd'] / o.price_usd - 1).abs() <= TOL_PRICE))
        # The portals do not name their areas the same way: the total of one can be the covered area of the other.
        area = ((total / o.area_m2 - 1).abs() <= TOL_AREA) | ((covered / o.area_m2 - 1).abs() <= TOL_AREA) \
            | ((covered / o.area_covered_m2 - 1).abs() <= TOL_AREA)
        found[i] |= set(groups[(alike & area).to_numpy()])
    return found


def without_copies(found, groups):
    """True for the rows that are not a possible copy of any home of `groups` (the ones being predicted)."""
    groups = set(map(str, groups))
    return np.array([not (f & groups) for f in found], dtype=bool)
