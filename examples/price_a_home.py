"""Prices one home with the final model and its 80 % interval.

    python examples/price_a_home.py                                   # an invented apartment in Cumbayá
    python examples/price_a_home.py --sector tumbaco --type house --area 320 --covered 220 --bedrooms 4 \
        --bathrooms 4 --parking 2 --age 5 --features garden bbq view

The model is trained on the spot (a few seconds) on the training set of HOUSE_PRICES_DATA, by default the synthetic sample.
With the sample the price shows how the code works and says nothing about the real market.
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
import model  # noqa: E402
from evaluation import grouped_partitions  # noqa: E402
from paths import DATA, TRAIN_FILE, VERSION, saved  # noqa: E402

FEATURES = [name.removeprefix('desc_') for name in model.KEYWORDS]
CENTERS = {'cumbaya': (-0.204, -78.428), 'puembo': (-0.181, -78.347), 'tumbaco': (-0.215, -78.401)}


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--sector', choices=sorted(CENTERS), default='cumbaya')
    parser.add_argument('--type', choices=['apartment', 'house'], default='apartment')
    parser.add_argument('--area', type=float, default=130, help='total published area, m²')
    parser.add_argument('--covered', type=float, default=115, help='built area, m²')
    parser.add_argument('--bedrooms', type=int, default=3)
    parser.add_argument('--bathrooms', type=int, default=3)
    parser.add_argument('--parking', type=int, default=2, help='parking spaces')
    parser.add_argument('--age', type=float, default=0, help='years; 0 is brand new')
    parser.add_argument('--project', action='store_true', help='a unit of a new development')
    parser.add_argument('--latitude', type=float, help='default: a central point of the sector')
    parser.add_argument('--longitude', type=float)
    parser.add_argument('--features', nargs='*', choices=FEATURES, default=['gym', 'security', 'terrace'],
                        help='what the description of the listing mentions')
    return parser.parse_args(argv)


def home(a):
    """One row with the columns the pipeline receives."""
    latitude, longitude = CENTERS[a.sector] if a.latitude is None or a.longitude is None else (a.latitude, a.longitude)
    row = dict(area_m2=a.area, area_covered_m2=a.covered, bathrooms=a.bathrooms, age_years=a.age, is_project_unit=int(a.project),
               bedrooms=a.bedrooms, parking_spaces=a.parking, sector=a.sector, property_type=a.type,
               latitude=latitude, longitude=longitude, group_id='new home')
    row.update({f'desc_{name}': int(name in a.features) for name in FEATURES})
    return model.prepare(pd.DataFrame([row]))


def estimate(one_home):
    """(price, low, high). The 80 % interval is conformal: the 80th percentile of the log error of homes not seen in training."""
    parameters = json.loads(saved(f'final_config_{VERSION}.json').read_text(encoding='utf-8'))['final']['XGBoost']
    percentile = parameters.pop('percentile')
    build = lambda: model.pipeline(XGBRegressor(**parameters, n_jobs=1, random_state=42), percentile)  # noqa: E731
    train = pd.read_csv(DATA / 'processed' / TRAIN_FILE, low_memory=False)
    X, y = model.prepare(train), train['price_usd'].to_numpy(float)
    unseen = np.empty(len(y))
    for fit_rows, check_rows in grouped_partitions(train['group_id'], seeds=[42]):       # each home predicted once
        unseen[check_rows] = build().fit(X.iloc[fit_rows], y[fit_rows]).predict(X.iloc[check_rows])
    q = np.quantile(np.abs(np.log(y / unseen)), 0.8)
    price = float(build().fit(X, y).predict(one_home)[0])
    return price, price * np.exp(-q), price * np.exp(q)


def main(argv=None):
    a = arguments(argv)
    price, low, high = estimate(home(a))
    print(f'{a.type.capitalize()} in {a.sector.capitalize()}, {a.covered:g} m² built of {a.area:g} m², {a.bedrooms} bedrooms')
    print(f'Estimated asking price: USD {price:,.0f}')
    print(f'80 % interval:          USD {low:,.0f} to {high:,.0f}')
    if DATA.name == 'sample':
        print('Trained on the synthetic sample of invented homes: not a price of the real market.')


if __name__ == '__main__':
    main()
