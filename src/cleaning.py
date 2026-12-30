"""Cleaning of the listings of Portal A: from the raw tables to one row per property, and the separation of the test set.

`notebooks/01_cleaning.ipynb` calls these functions in order and explains the reasons of each step. Three rules hold for all
of them: a missing value is NaN, never 0; no area or feature is ever corrected by looking at the price; and every filter
writes down how many records there were before and after it.
"""
import re
import unicodedata

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from description import keywords, normalize_text, process, remove_price, single_price

SECTORS = ('cumbaya', 'tumbaco', 'puembo')
TYPES = ('house', 'apartment')
UNIT_TYPES = {'casa': 'house', 'departamento': 'apartment', 'apartamento': 'apartment'}   # labels are in Spanish
MIN_PRICE_USD = 15_000                    # below this, a "sale" is a monthly rent or a typing mistake

# Patterns read the titles and descriptions of the listings, which are in Spanish.
RENTAL = r'\b(?:arriendo|arrienda|arrendamiento|renta|alquiler|alquila)\b'
LAND_TITLE = r'^\s*(?:terreno|lote)s?\b'
FROM_PRICE = (r'(?:desde\s*(?:\$|usd)\s*\d|precios?\s+(?:de\s+lanzamiento\s+)?desde\s*\$?\s*\d'
              r'|desde\s+\d{2,3}[.,]\s?\d{3}\s*(?:\$|usd))')
OUT_OF_SCOPE = (r'derechos\s*y\s*acciones'                             # a share of the property is sold, not the property
                r'|superficie de [\d. ]+\s*m2,? para construir'         # land to build on
                r'|^\W*(?:&quot;)?\s*venta\s+(?:\w+\s+)?terreno\b')     # "land for sale"
SEVERAL_HOMES = (r'\b(?:consta de|son|incluye|se venden?|venta de)\s+(?:\d|dos|tres)\s+(?:casas|departamentos)\b'
                 r'|\bdepartamentos juntos\b')

# Validity of the areas.
MIN_AREA = 20                             # m²: less than this is not a home
MIN_M2_PER_BEDROOM = 15
MAX_COVERED_PER_BEDROOM = 400             # m² of covered area per bedroom: above it, the area was misread
MAX_APARTMENT = 1000                      # m²
MAX_HOUSE_COVERED = 3000                  # m²
MAX_M2_PER_ROOM = {'apartment': 120, 'house': 400}   # per (bedrooms + 1), only when correcting
MAX_TOTAL_TO_COVERED = 50                 # land of up to 50 times the built area (there are country estates)
MAX_HOUSE_TOTAL_ALONE = 20000             # m² of a house whose covered area is unknown
DIVISORS = (1000, 100)                    # a lost decimal or thousands separator

# Tolerances for recognizing the same property in two listings.
TOL_PRICE, TOL_AREA, TOL_YEAR = 0.02, 0.05, 2

VALUES = ['area_m2', 'area_covered_m2', 'bedrooms', 'bathrooms', 'half_bathrooms', 'age_years']


class Log:
    """Table with the number of records before and after each step."""

    def __init__(self):
        self.steps = []

    def __call__(self, step, before, after, note=''):
        self.steps.append({'step': step, 'before': len(before), 'after': len(after),
                           'change': len(after) - len(before), 'note': note})
        return after

    def table(self):
        return pd.DataFrame(self.steps).set_index('step')


def plain(text):
    """Lowercase and without accents."""
    return unicodedata.normalize('NFKD', str(text or '')).encode('ascii', 'ignore').decode().lower().strip()


# ---------------------------------------------------------------- 1. raw tables
def read_raw(folder):
    """The four tables of the extraction: search cards, detail pages, units of the projects and third pass."""
    ids = {'listing_id': str, 'project_listing_id': str, 'unit_id': str}
    cards, details, units, third = (pd.read_csv(folder / f'portal_a_{name}.csv', dtype=ids)
                                    for name in ('cards', 'details', 'units', 'third_pass'))
    details = details.sort_values('fetched_at').drop_duplicates('listing_id', keep='last')      # the most recent page
    third = third.sort_values('fetched_at').drop_duplicates('listing_id', keep='last')
    return cards, details, units.drop_duplicates('unit_id', keep='last'), third


# ---------------------------------------------------------------- 2. filters
def expand_projects(df, details, units):
    """Replaces each project, which only has a "from" price, with its units for sale. Suites and premises are left out."""
    is_project = df['is_project'].astype(bool)
    projects = df[is_project].set_index('listing_id')
    normal = df[~is_project].drop(columns='is_project').assign(is_project_unit=False, project_listing_id=None)
    normal = normal.merge(details.add_prefix('d_').rename(columns={'d_listing_id': 'listing_id'}).drop(columns='d_fetched_at'),
                          on='listing_id', how='left')
    rows, excluded = [], {}
    for u in units[units['project_listing_id'].isin(projects.index)].itertuples(index=False):
        kind = UNIT_TYPES.get(plain(u.unit_type))
        if kind is None:
            excluded[u.unit_type] = excluded.get(u.unit_type, 0) + 1
            continue
        p = projects.loc[u.project_listing_id]
        rows.append({'listing_id': u.unit_id, 'scrape_date': p['scrape_date'], 'property_type': kind,
                     'is_project_unit': True, 'project_listing_id': u.project_listing_id, 'price_usd': u.price_usd,
                     'location_label': p['location_label'], 'title': p['title'], 'd_bedrooms': u.bedrooms,
                     'd_bathrooms': u.bathrooms, 'd_half_bathrooms': u.half_bathrooms, 'd_parking_spaces': u.parking_spaces,
                     'd_parking_source': 'structured', 'd_mentions_parking': pd.notna(u.parking_spaces),
                     'd_age_label': u.age_label, 'd_area_total_m2': u.area_total_m2, 'd_area_covered_m2': u.area_covered_m2})
    expanded = pd.DataFrame(rows)
    with_units = expanded['project_listing_id'].nunique() if len(expanded) else 0
    note = (f'{len(projects)} projects -> {len(expanded)} units of {with_units} projects; excluded: {sum(excluded.values())} '
            'suites, offices and commercial premises')
    return pd.concat([normal, expanded], ignore_index=True), note


def sector_of(label):
    """'Cumbayá, Quito' -> 'cumbaya'; None if it names no sector, or more than one."""
    found = [s for s in SECTORS if re.search(rf'\b{s}\b', plain(label))]
    return found[0] if len(found) == 1 else None


def filter_listings(cards, details, units, third, log):
    df = log('1. Raw cards', cards, cards)
    df = log('2. Remove repeated cards (same listing)', df, df.drop_duplicates('listing_id').copy(),
             'same listing in several searches or pages')
    df = log('3. Only houses and apartments', df, df[df['property_type'].isin(TYPES)])
    expanded, note = expand_projects(df, details, units)
    df = log('4. Replace projects with their units', df, expanded, note)

    title = df['title'].map(plain)
    # "Sale or rent" is for sale; and a title that starts with the land but talks about the construction is a house.
    rental = title.str.contains(RENTAL) & ~title.str.contains(r'\bvent|\bvend')
    land = title.str.contains(LAND_TITLE) & ~title.str.contains(r'construc|dormitor|habitaci|planta|area social')
    df = log('5. Remove titles of rentals only, or of land', df, df[~(rental | land)],
             f'rentals only: {int(rental.sum())}, land: {int(land.sum())}')

    # A missing or absurd price is rescued if the description has a single clear sale price.
    text_price = df['listing_id'].map(third.set_index('listing_id')['description']).map(single_price)
    rescue = (df['price_usd'].isna() | (df['price_usd'] < MIN_PRICE_USD)) & text_price.notna()
    df = df.assign(price_usd=df['price_usd'].mask(rescue, text_price), price_from_description=rescue)
    df = log('6. Require a price in USD', df, df[df['price_usd'] > 0], f'rescued from the description: {int(rescue.sum())}')
    df = log(f'7. Remove prices < {MIN_PRICE_USD:,} USD (probable rental or mistake)', df, df[df['price_usd'] >= MIN_PRICE_USD])
    df = df.assign(sector=df['location_label'].map(sector_of))
    return log('8. Sector according to the location label', df, df[df['sector'].notna()].copy(), 'the rest is out of scope')


# ---------------------------------------------------------------- 3. data of the detail page
def add_details(df):
    """Detail page first, card if it is missing. If both exist and differ, the difference is written down."""
    df = df.copy()
    conflicts = [[] for _ in range(len(df))]
    df['half_bathrooms'] = df['d_half_bathrooms']
    for field in ('bedrooms', 'bathrooms'):
        card, detail = df[field], df[f'd_{field}']
        for i in np.flatnonzero((card.notna() & detail.notna() & (card != detail)).to_numpy()):
            conflicts[i].append(f'{field}:card={card.iloc[i]:g},detail={detail.iloc[i]:g}')
        df[field] = detail.where(detail.notna(), card)

    # Parking spaces: structured field of the page > card > number in the text of the page.
    card, detail, origin = df['parking_spaces'], df['d_parking_spaces'], df['d_parking_source'].astype(object)
    structured, text = detail.notna() & (origin == 'structured'), detail.notna() & (origin == 'text')
    for i in np.flatnonzero((structured & card.notna() & (card != detail)).to_numpy()):
        conflicts[i].append(f'parking_spaces:card={card.iloc[i]:g},detail={detail.iloc[i]:g}')
    df['parking_spaces'] = detail.where(structured, card).where(structured | card.notna(), detail.where(text))
    df['parking_source'] = np.select([structured, card.notna(), text], ['structured', 'card', 'text'], default=None)
    df['mentions_parking'] = df['parking_spaces'].notna() | df['d_mentions_parking'].eq(True)

    df['area_m2'] = df['area_total_m2'].where(df['area_total_m2'].notna(), df['d_area_total_m2'])
    df['area_covered_m2'] = df['d_area_covered_m2'].where(df['d_area_covered_m2'] > 0)

    # "Brand new" and "under construction" are 0 years; the difference stays in `condition`.
    label = df['d_age_label'].map(lambda x: plain(x) if pd.notna(x) else '')
    new, building = label.str.contains('estrenar'), label.str.contains('construccion')
    years = df['d_age_years']
    df['age_source'] = np.select([years.notna(), new | building], ['years', 'label'], default=None)
    df['age_years'] = years.mask(new | building, years.fillna(0).clip(upper=0))
    df['condition'] = np.select([building, new | (df['age_years'] == 0), df['age_years'] > 0],
                                ['under_construction', 'brand_new', 'used'], default=None)
    df['listing_conflicts'] = ['; '.join(c) if c else None for c in conflicts]
    return df.drop(columns=[c for c in df if c.startswith('d_')] + ['area_total_m2'])


# ---------------------------------------------------------------- 4. areas that lost their decimal separator
def fix_areas(df):
    """Tries to divide an out-of-range area by 1000 or 100; if no result is plausible, it becomes NaN. Never uses the price."""
    df = df.copy()
    changes = []
    bedrooms = df['bedrooms'].fillna(1).clip(lower=1)
    low = np.maximum(MIN_AREA, MIN_M2_PER_BEDROOM * bedrooms)
    high = df['property_type'].map(MAX_M2_PER_ROOM) * (bedrooms + 1)

    def fix(i, col, lo, hi, reason):
        v = df.at[i, col]
        fixed = next((round(v / d, 2) for d in DIVISORS if lo <= v / d <= hi), np.nan)
        df.at[i, col] = fixed
        changes.append((i, col, v, fixed, reason))

    apartment = df['property_type'] == 'apartment'
    for i in df.index[df['area_covered_m2'].notna()]:
        limit = MAX_APARTMENT if apartment[i] else MAX_HOUSE_COVERED
        if df.at[i, 'area_covered_m2'] > limit:
            fix(i, 'area_covered_m2', low[i], min(limit, high[i]), f'covered > {limit}')
    for i in df.index[df['area_m2'].notna()]:
        total, covered = df.at[i, 'area_m2'], df.at[i, 'area_covered_m2']
        if apartment[i]:
            if total > MAX_APARTMENT:
                fix(i, 'area_m2', low[i], min(MAX_APARTMENT, high[i]), f'apartment > {MAX_APARTMENT}')
        elif pd.notna(covered) and total > MAX_TOTAL_TO_COVERED * covered:
            fix(i, 'area_m2', max(MIN_AREA, 0.8 * covered), MAX_TOTAL_TO_COVERED * covered,
                f'total > {MAX_TOTAL_TO_COVERED} × covered')
        elif pd.isna(covered) and total > MAX_HOUSE_TOTAL_ALONE:
            fix(i, 'area_m2', low[i], MAX_HOUSE_TOTAL_ALONE, f'house without covered area > {MAX_HOUSE_TOTAL_ALONE}')
    for col in ('area_covered_m2', 'area_m2'):                     # too small for its bedrooms: there is nothing to recover
        small = df[col].notna() & (df[col] < low)
        changes += [(i, col, df.at[i, col], np.nan, f'< {MIN_AREA} m² or < {MIN_M2_PER_BEDROOM} m² per bedroom')
                    for i in df.index[small]]
        df.loc[small, col] = np.nan
    changes = pd.DataFrame(changes, columns=['row', 'column', 'before', 'after', 'reason'])
    notes = {i: '; '.join(f"{c}:{b:g}->{'NA' if pd.isna(a) else f'{a:g}'}" for c, b, a in zip(g['column'], g['before'], g['after']))
             for i, g in changes.groupby('row')}
    df['area_correction'] = pd.Series(notes, dtype=object).reindex(df.index)
    return df, changes


# ---------------------------------------------------------------- 5. scope according to the text
def filter_scope(df, third, log):
    title, single = df['title'].map(plain), ~df['is_project_unit']
    df = log('8b. Remove listings with a "from" price (range of a project)', df,
             df[~(title.str.contains(FROM_PRICE) & single)].copy(),
             'the price is the minimum of a project, not that of a specific property')
    df = log('8c. Remove sales of partial ownership rights and of land', df,
             df[~df['title'].map(plain).str.contains(OUT_OF_SCOPE)].copy(),
             'they are not the sale of a whole house or apartment')
    misread = df['area_covered_m2'] / df['bedrooms'].clip(lower=1) > MAX_COVERED_PER_BEDROOM
    df.loc[misread, 'area_covered_m2'] = np.nan

    # If the text has one clear price and it is not the published one, nobody knows which is valid: choosing one would be
    # guessing the target.
    description = df['listing_id'].map(third.set_index('listing_id')['description'])
    text_price = description.map(single_price)
    contradicts = text_price.notna() & ((text_price / df['price_usd'] - 1).abs() > 0.10)
    df = log('8d. Remove listings whose price contradicts the one in their description', df, df[~contradicts].copy(),
             'a single clear sale price in the text, different by more than 10 %')

    text = description[df.index].map(lambda s: remove_price(normalize_text(s)) if isinstance(s, str) else '')
    from_price = ~df['is_project_unit'] & text.str.contains(r'\bdesde\s+<price>')
    several = text.str.contains(SEVERAL_HOMES)
    return log('8e. Remove "from" prices and sales of several homes, according to the description', df,
               df[~(from_price | several)].copy(),
               f'"from" price: {int(from_price.sum())}; several homes: {int(several.sum())}')


# ---------------------------------------------------------------- 6. the same property in several listings
def near(a, b, tol):
    return abs(a - b) <= tol * max(a, b)


class Union:
    """Union-find: which elements ended up in the same set."""

    def __init__(self, items):
        self.parent = {x: x for x in items}

    def root(self, x):
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def join(self, x, y):
        self.parent[self.root(x)] = self.root(y)


def same_property(a, b):
    if a.is_project_unit and b.is_project_unit and a.project_listing_id == b.project_listing_id:
        return False                                               # two units of a project are two properties
    if pd.notna(a.bathrooms) and pd.notna(b.bathrooms) and a.bathrooms != b.bathrooms:
        return False
    if pd.notna(a.year) and pd.notna(b.year) and abs(a.year - b.year) > TOL_YEAR:
        return False
    if not near(a.price_usd, b.price_usd, TOL_PRICE):
        return False
    pairs = [(x, y) for x, y in ((a.area_m2, b.area_m2), (a.area_covered_m2, b.area_covered_m2))
             if pd.notna(x) and pd.notna(y) and x > 0 and y > 0]
    return any(near(x, y, TOL_AREA) for x, y in pairs) if pairs else a.price_usd == b.price_usd


def first_pass(df):
    """Complete linkage: a listing enters a group only if it matches all its members. With single linkage, different units of
    a building were chained (A≈B, B≈C, but A and C are different apartments)."""
    df = df.sort_index().reset_index(drop=True)
    group_of, next_id = [-1] * len(df), 0
    kind = pd.Categorical(df['property_type'], TYPES, ordered=True)
    for _, block in df.groupby([df['sector'], kind, df['bedrooms'].fillna(-1)], observed=True):
        groups = []
        # A listing enters the first compatible group, so the order is fixed: by price and, on a tie, by identifier.
        for i in block.sort_values(['price_usd', 'listing_id'], kind='mergesort').index:
            row = df.loc[i]
            for members in groups:
                if all(same_property(row, df.loc[j]) for j in members):
                    members.append(i)
                    break
            else:
                groups.append([i])
        for members in groups:
            for j in members:
                group_of[j] = next_id
            next_id += 1
    return df.assign(property_id=[f'P{g + 1:05d}' for g in group_of])


def second_pass(df):
    """Property against property: joins what the first pass left apart because one listing did not match all the others.
    Returns the listings with their new `property_id` and the pairs that look alike but have different total areas: the same
    house model on another lot, or the same property badly published. Those are not joined, but they share a group."""
    def summary(g):
        positive = lambda v: sorted(v[v.notna() & (v > 0)].tolist())
        return pd.Series({'sector': g['sector'].iloc[0], 'property_type': g['property_type'].iloc[0],
                          'bedrooms': g['bedrooms'].dropna().min(), 'bathrooms': g['bathrooms'].dropna().min(),
                          'year': g['year'].dropna().median(), 'low': g['price_usd'].min(), 'high': g['price_usd'].max(),
                          'total': positive(g['area_m2']), 'covered': positive(g['area_covered_m2']),
                          'unit': bool(g['is_project_unit'].any())})

    res = df.groupby('property_id').apply(summary, include_groups=False)
    twins, union = [], Union(res.index)
    prices = {pid: (r.low, r.high) for pid, r in res.iterrows()}

    def compatible(a, b):
        if not (near(a.low, b.low, TOL_PRICE) or near(a.high, b.high, TOL_PRICE)):
            return False
        alike = [(x, y) for p, q in ((a.total, b.total), (a.covered, b.covered)) for x in p for y in q if near(x, y, TOL_AREA)]
        if not alike:
            return False
        if a.total and b.total and not any(near(x, y, TOL_AREA) for x in a.total for y in b.total):
            twins.append((a.Index, b.Index))
            return False
        exact_copy = a.low == b.low and any(x == y for x, y in alike)
        return not (pd.notna(a.year) and pd.notna(b.year) and abs(a.year - b.year) > TOL_YEAR and not exact_copy)

    for _, block in res[~res['unit']].groupby(['sector', 'property_type', 'bedrooms', 'bathrooms']):
        rows = list(block.sort_values('low').itertuples())
        for k, x in enumerate(rows):
            for y in rows[k + 1:]:
                if y.low > x.high * (1 + TOL_PRICE):
                    break
                rx, ry = union.root(x.Index), union.root(y.Index)
                if rx == ry or not compatible(x, y):
                    continue
                low, high = min(prices[rx][0], prices[ry][0]), max(prices[rx][1], prices[ry][1])
                if high <= low * 1.03:                              # no chaining: the whole group stays within 3 %
                    union.join(rx, ry)
                    prices[ry] = (low, high)
    df = df.assign(property_id=df['property_id'].map(union.root))
    return df, sorted({tuple(sorted((union.root(x), union.root(y)))) for x, y in twins if union.root(x) != union.root(y)})


def merge_group(group):
    """The most complete listing represents the property; what it lacks is filled in from the others. The price is its own."""
    group = group.sort_values('listing_id')
    complete = group[VALUES + ['parking_spaces']].notna().sum(axis=1)
    order = group.assign(_c=-complete).sort_values(['_c', 'listing_id'], kind='mergesort')
    rep = order.iloc[0].copy()
    for c in VALUES + ['condition', 'age_source']:
        if pd.isna(rep[c]):
            values = order[c].dropna()
            rep[c] = values.iloc[0] if len(values) else np.nan
    parking = group[group['parking_spaces'].notna()]
    if len(parking):
        best = parking.assign(_r=parking['parking_source'].map({'structured': 0, 'card': 1, 'text': 2})).sort_values('_r').iloc[0]
        rep['parking_spaces'], rep['parking_source'] = best['parking_spaces'], best['parking_source']
    units = group.loc[group['is_project_unit'], 'project_listing_id'].dropna()
    differ = [c for c in ('bedrooms', 'bathrooms', 'parking_spaces', 'year') if group[c].dropna().nunique() > 1]
    rep['mentions_parking'] = bool(group['mentions_parking'].any())
    rep['conflicts'] = '|'.join(differ) or None
    rep['listing_conflicts'] = ' || '.join(group['listing_conflicts'].dropna()) or None
    rep['area_correction'] = ' || '.join(group['area_correction'].dropna()) or None
    rep['price_from_description'] = bool(group['price_from_description'].any())
    rep['n_listings'], rep['listing_ids'] = len(group), '|'.join('portal_a:' + group['listing_id'])
    rep['price_min_usd'], rep['price_max_usd'] = group['price_usd'].min(), group['price_usd'].max()
    rep['is_project_unit'] = bool(group['is_project_unit'].any())
    rep['project'] = f'portal_a:{units.iloc[0]}' if len(units) else None
    return rep


def deduplicate(df, log):
    year = int(str(df['scrape_date'].iloc[0])[:4])
    listings, twins = second_pass(first_pass(df.assign(year=year - df['age_years'])))
    homes = listings.groupby('property_id').apply(merge_group, include_groups=False).reset_index()
    log('9. Merge the same property (across listings)', listings, homes,
        f'price ±{TOL_PRICE:.0%}, area ±{TOL_AREA:.0%}, year ±{TOL_YEAR}; same sector, type, bedrooms and bathrooms')
    return homes, twins


# ---------------------------------------------------------------- 7. groups that must stay on the same side of any split
def add_groups(homes, twins):
    """`group_id`: units of a project, plus near duplicates that could be the same property with another price."""
    first = homes['project'].where(homes['project'].notna(), homes['property_id'])
    group_of, union = dict(zip(homes['property_id'], first)), Union(first)
    for x, y in twins:
        union.join(group_of[x], group_of[y])
    known = homes.assign(group_id=first)[homes['area_covered_m2'].notna()]
    for _, block in known.groupby(['property_type', 'sector', 'bedrooms', 'bathrooms']):
        rows = list(block.sort_values('area_covered_m2')[['group_id', 'area_covered_m2', 'area_m2', 'price_usd']]
                    .itertuples(index=False))
        for k, x in enumerate(rows):
            for y in rows[k + 1:]:
                if y.area_covered_m2 > x.area_covered_m2 * 1.01:
                    break
                total = pd.isna(x.area_m2) or pd.isna(y.area_m2) or near(x.area_m2, y.area_m2, 0.05)
                if total and near(x.price_usd, y.price_usd, 0.10):
                    union.join(x.group_id, y.group_id)
    return homes.assign(group_id=first.map(union.root))


# ---------------------------------------------------------------- 8. contradictions
CHECKS = {
    'A_bathrooms_vs_bedrooms': lambda d: d['bathrooms'] > 2 * d['bedrooms'] + 2,
    'B_area_per_room': lambda d: d['area_m2'] / (d['bedrooms'] + d['bathrooms']) < 8,
    'C_house_one_bedroom_large': lambda d: (d['property_type'] == 'house') & (d['bedrooms'] <= 1) & (d['area_m2'] >= 150),
    'D_zero_bedrooms': lambda d: d['bedrooms'] == 0,
}


def flag_contradictions(homes):
    """A large value is not implausible by itself; a contradiction inside the row is. It is flagged, not corrected."""
    hits = pd.DataFrame({name: check(homes).fillna(False).astype(bool) for name, check in CHECKS.items()})
    return homes.assign(plausibility_flags=hits.apply(lambda r: '|'.join(hits.columns[r]) or None, axis=1))


# ---------------------------------------------------------------- 9. third pass and description
def add_third_pass(homes, third):
    """Exact coordinates, columns read from the description and signals of the listing. It only fills in missing values,
    except for a covered area that is impossible while the one in the text is plausible."""
    homes = homes.copy()
    third = third.reset_index(drop=True)
    third = third.join(pd.DataFrame([process(t) for t in third['description']]))
    inside = third['latitude'].between(-0.27, -0.12) & third['longitude'].between(-78.47, -78.30)
    third['exact'] = third['location_is_exact'].eq(True) & inside
    third['days_listed'] = (pd.to_datetime(third['fetched_at'])
                            - pd.to_datetime(third['published_at'], format='ISO8601').dt.tz_localize(None)).dt.days
    by_id = third.set_index('listing_id')
    key = homes['listing_ids'].map(lambda ids: next((k for k in ids.replace('portal_a:', '').split('|') if k in by_id.index), None))
    x = by_id.reindex(key).set_axis(homes.index)
    homes['has_third_pass'] = key.notna()
    filled = [[] for _ in range(len(homes))]

    def fill(target, value, label, origin=None):
        missing = homes[target].isna() & value.notna()
        homes.loc[missing, target] = value[missing]
        if origin:
            homes.loc[missing, origin] = 'description'
        for i in np.flatnonzero(missing.to_numpy()):
            filled[i].append(label)
        return int(missing.sum())

    for c in ('latitude', 'longitude', 'area_land_m2', 'n_floors'):
        homes[c] = np.nan
    stats = {'properties_with_third_pass': int(key.notna().sum()),
             'coordinates': fill('latitude', x['latitude'].where(x['exact'].eq(True)), 'coordinates')}
    homes.loc[homes['latitude'].notna(), 'longitude'] = x['longitude']

    per_bedroom, total = homes['bedrooms'].clip(lower=1), homes['area_m2']

    def valid(v):
        return ((v >= MIN_AREA) & (v >= MIN_M2_PER_BEDROOM * per_bedroom) & (v / per_bedroom <= MAX_COVERED_PER_BEDROOM)
                & ~(v > total * 1.05))

    text_area = x['desc_area_built']
    stats['land_area'] = fill('area_land_m2', x['desc_area_land'], 'land_area')
    stats['covered_area'] = fill('area_covered_m2', text_area.where(valid(text_area)), 'covered_area')
    stats['parking_spaces'] = fill('parking_spaces', x['desc_parking'], 'parking_spaces', 'parking_source')
    stats['age'] = fill('age_years', x['desc_years'], 'age', 'age_source')

    # Portal against text: the plausible one wins; if both are, the portal stays and the conflict is flagged, unless the text
    # matches the total area (another definition, not a mistake). The price never decides which area is right.
    covered = homes['area_covered_m2'].copy()
    impossible, plausible = covered.notna() & ~valid(covered), text_area.notna() & valid(text_area)
    replace = impossible & plausible
    homes['description_area_conflict'] = (text_area.notna() & covered.notna() & ~(text_area / covered).between(0.75, 1.25)
                                          & ~(text_area / total).between(0.95, 1.05) & ~replace)
    homes.loc[replace, 'area_covered_m2'] = text_area[replace]
    homes.loc[impossible & ~plausible, 'area_covered_m2'] = np.nan
    for i in np.flatnonzero(replace.to_numpy()):
        filled[i].append('covered_area (impossible in the portal)')
    stats['impossible_portal_covered_area'] = int(replace.sum())
    stats['impossible_covered_area_removed'] = int((impossible & ~plausible).sum())
    stats['description_area_conflict'] = int(homes['description_area_conflict'].sum())
    stats['price_from_description'] = int(homes['price_from_description'].sum())
    stats['n_floors'] = fill('n_floors', x['desc_floors'], 'n_floors')
    homes['filled_from_description'] = [', '.join(c) or None for c in filled]

    homes['area_garden_m2'], homes['hoa_fee_usd'] = x['desc_area_garden'], x['desc_hoa_fee']
    signals = ['desc_length', 'n_photos', 'n_features', 'days_listed', 'clean_description']
    flags = [c for c in keywords('') if c != 'desc_brand_new']     # brand new is already in `condition`
    homes[signals + flags] = x[signals + flags]
    return homes, stats, flags


COLUMNS = ['price_usd', 'sector', 'property_type', 'area_m2', 'area_covered_m2', 'area_land_m2', 'bedrooms', 'bathrooms',
           'half_bathrooms', 'parking_spaces', 'age_years', 'condition', 'n_floors', 'latitude', 'longitude',
           'is_project_unit', 'property_id', 'group_id', 'source', 'n_listings', 'listing_ids', 'extraction_date',
           'price_min_usd', 'price_max_usd', 'parking_source', 'mentions_parking', 'age_source', 'conflicts',
           'listing_conflicts', 'plausibility_flags', 'area_correction', 'has_third_pass', 'filled_from_description',
           'description_area_conflict', 'price_from_description', 'area_garden_m2', 'hoa_fee_usd', 'desc_length', 'n_photos',
           'n_features', 'days_listed', 'clean_description']


def final_columns(homes, flags):
    return homes.assign(source='portal_a').rename(columns={'scrape_date': 'extraction_date'})[COLUMNS + flags]


# ---------------------------------------------------------------- 10. test set
def split_test(final, previous=None, seed=42, test_size=0.2):
    """True for the test rows. Whole groups go to one side. With a `previous` split (columns listing_id and side), what was in
    the test set stays there and a group with listings on both sides goes to training, so that no property already used to make
    decisions can reach the test set; only the new groups are drawn at random."""
    train, test = set(), set()
    if previous is not None:
        ids = final['listing_ids'].str.split('|')
        sides = [set(previous.loc[previous['side'] == s, 'listing_id']) for s in ('train', 'test')]
        train, test = (set(final.loc[ids.map(lambda v: any(k in side for k in v)), 'group_id']) for side in sides)
    new = final[~final['group_id'].isin(train | test)]
    if new.empty:                                                   # everything was already in the previous version
        return final['group_id'].isin(test - train)
    _, chosen = next(GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed).split(new, groups=new['group_id']))
    return final['group_id'].isin((test - train) | set(new.iloc[chosen]['group_id']))
