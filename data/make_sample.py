"""Generates the synthetic sample of `data/sample/`, so that anyone can run the project without the private dataset.

    python data/make_sample.py

**No home of the sample exists.** The script does not read the private dataset: every home is drawn at random from the
summary figures written below (rounded shares, medians and spreads) and from an invented price formula. The descriptions
come from a handful of templates, in Spanish because the cleaning reads Spanish text. The sample reproduces the shape of the
problem (repeated listings, projects with units, areas without their decimal separator, contradictory prices, missing
values), not its results: the figures of the report come from the private dataset.

It writes the raw tables. `notebooks/01_cleaning.ipynb` turns them into the training and test sets.
"""
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
N_HOMES = 620
OUT = Path(__file__).resolve().parent / 'sample' / 'raw' / 'portal_a'

# Rounded summary figures of each sector: share of the listings, share of houses, center and spread of the coordinates, and
# level of the prices (1 = the most expensive).
SECTORS = {'cumbaya': ('Cumbayá, Quito', 0.54, 0.40, (-0.205, -78.430), 0.012, 1.00),
           'tumbaco': ('Tumbaco, Quito', 0.33, 0.70, (-0.215, -78.400), 0.012, 0.75),
           'puembo': ('Puembo, Quito', 0.13, 0.80, (-0.180, -78.355), 0.010, 0.80)}
STREETS = ['Los Ejemplos', 'Las Muestras', 'El Modelo', 'La Prueba', 'Los Datos', 'El Promedio', 'La Mediana', 'Las Curvas']
AMENITIES = {'piscina': 0.35, 'jardin': 0.55, 'area de bbq': 0.45, 'vista panoramica': 0.15, 'gimnasio': 0.30,
             'terraza': 0.30, 'estudio': 0.25, 'chimenea': 0.20, 'sauna': 0.20, 'cuarto de servicio': 0.25,
             'porcelanato': 0.20, 'acabados de lujo': 0.35, 'seguridad 24 horas': 0.40, 'pisos de madera': 0.03}


def make_home(rng):
    names = list(SECTORS)
    sector = names[rng.choice(3, p=[SECTORS[s][1] for s in names])]
    label, _, houses, center, spread, level = SECTORS[sector]
    house = rng.random() < houses
    bedrooms = int(rng.choice([2, 3, 4, 5], p=[0.05, 0.57, 0.28, 0.10] if house else [0.45, 0.53, 0.01, 0.01]))
    covered = round(float((75 if house else 42) * bedrooms * rng.lognormal(0, 0.25)), 1)
    total = round(covered * (float(rng.uniform(1.2, 4.0)) if house else float(rng.uniform(1.0, 1.2))), 1)
    new = rng.random() < 0.35
    amenities = [a for a, p in AMENITIES.items() if rng.random() < p]
    age = 0 if new else int(rng.integers(1, 30))
    lat, lon = (round(c + float(rng.normal(0, spread)), 5) for c in center)
    # Invented price formula: it only has to be reasonable, so that a model has something to learn. Inside each sector, prices
    # rise towards the north-east: it is what the neighbors of a home can tell and its sector cannot.
    place = np.exp(0.18 * np.tanh((lat - center[0]) / spread) + 0.18 * np.tanh((lon - center[1]) / spread))
    price = (1500 * level * place * covered ** 0.95 * (total / covered) ** 0.2 * (1 - 0.006 * age)
             * (1 + 0.03 * len(amenities)) * rng.lognormal(0, 0.24))
    return {'label': label, 'type': 'house' if house else 'apartment', 'bedrooms': bedrooms,
            'bathrooms': max(1, bedrooms + int(rng.integers(-1, 2))), 'half': int(rng.integers(0, 2)),
            'parking': int(rng.integers(1, 5 if house else 3)), 'covered': covered, 'total': total, 'age': age,
            'building': new and rng.random() < 0.3, 'amenities': amenities, 'price': int(round(price, -3)),
            'lat': lat, 'lon': lon,
            'street': str(rng.choice(STREETS))}


def describe(rng, h, price):
    kind = 'casa' if h['type'] == 'house' else 'departamento'
    text = [f'Hermosa {kind}' if kind == 'casa' else f'Hermoso {kind}', f'de {h["bedrooms"]} dormitorios en venta.']
    if rng.random() < 0.6:
        text.append(f'Area de construccion: {h["covered"]:.0f} m2.')
    if h['type'] == 'house' and rng.random() < 0.45:
        text.append(f'Area de terreno: {h["total"]:.0f} m2.')
    if h['type'] == 'house' and rng.random() < 0.25:
        text.append(f'Casa de {rng.integers(1, 4)} plantas.')
    if h['amenities']:
        text.append('Cuenta con ' + ', '.join(h['amenities']) + '.')
    if rng.random() < 0.55:
        text.append('Dentro de conjunto privado.')
    if rng.random() < 0.14:
        text.append(f'Alicuota ${rng.integers(40, 250)}.')
    if rng.random() < 0.35:
        text.append(f'Precio de venta ${price:,}'.replace(',', '.') + '.')
    return ' '.join(text)


def main():
    rng = np.random.default_rng(SEED)
    cards, details, units, third = [], [], [], []
    next_id = iter(range(900_000_001, 999_999_999))              # invented identifiers

    def add_page(lid, h, exact, description):
        """Third pass over a listing or a unit: its description and its pin on the map."""
        third.append({'listing_id': lid, 'fetched_at': '2026-12-02T12:00:00', 'description': description,
                      'street_address': f'Calle {h["street"]}', 'latitude': h['lat'], 'longitude': h['lon'],
                      'location_is_exact': exact, 'n_features': int(rng.integers(0, 25)), 'n_photos': int(rng.integers(3, 40)),
                      'published_at': f'2026-{rng.integers(3, 12):02d}-{rng.integers(1, 28):02d}T12:00:00Z'})

    def publish(h, price, title=None, text=None, project=False):
        """One listing: its card (sometimes seen twice), its page and its third pass."""
        lid, kind = str(next(next_id)), 'Casa' if h['type'] == 'house' else 'Departamento'
        card = {'listing_id': lid, 'scrape_date': '2026-12-01', 'property_type': h['type'], 'is_project': project,
                'price_usd': price, 'area_total_m2': h['total'], 'bedrooms': h['bedrooms'], 'bathrooms': h['bathrooms'],
                'parking_spaces': h['parking'], 'location_label': h['label'],
                'title': title or f'{kind} de {h["bedrooms"]} dormitorios en venta'}
        cards.extend([card] * (1 + int(rng.random() < 0.4)))
        if not project:
            details.append({'listing_id': lid, 'fetched_at': '2026-12-01T12:00:00', 'bedrooms': h['bedrooms'],
                            'bathrooms': h['bathrooms'], 'half_bathrooms': h['half'] if rng.random() < 0.88 else np.nan,
                            'parking_spaces': h['parking'] if rng.random() < 0.97 else np.nan, 'parking_source': 'structured',
                            'mentions_parking': True, 'area_total_m2': h['total'],
                            'age_label': 'En construcción' if h['building'] else 'A estrenar' if h['age'] == 0 else str(h['age']),
                            'age_years': h['age'] or np.nan, 'area_covered_m2': h['covered'] if rng.random() < 0.95 else np.nan})
        if rng.random() < 0.95:
            add_page(lid, h, rng.random() < 0.8, text or describe(rng, h, price))
        return lid

    homes = [make_home(rng) for _ in range(N_HOMES)]
    for h in homes:
        publish(h, h['price'])
        while rng.random() < 0.18:                               # the same home, published again with a slightly different price
            publish(h, int(round(h['price'] * float(rng.uniform(0.99, 1.01)), -2)))

    # Areas published without their decimal separator: 178.5 m² becomes 17850.
    for k in rng.choice(len(details), 8, replace=False):
        for col in ('area_total_m2', 'area_covered_m2'):
            details[k][col] = round(details[k][col] * 100)
        for c in cards:
            if c['listing_id'] == details[k]['listing_id']:
                c['area_total_m2'] = details[k]['area_total_m2']

    # Projects: a card with the minimum price and several units for sale.
    for _ in range(6):
        base = make_home(rng) | {'type': 'apartment', 'building': True, 'age': 0}
        lid = publish(base, base['price'], title='Proyecto de departamentos en venta', text='Proyecto en construccion.', project=True)
        level = float(rng.uniform(1100, 2300))                   # price per m² of this project
        exact = rng.random() < 0.8                               # one map pin for the whole building
        for k in range(int(rng.integers(5, 12))):
            bedrooms = int(rng.integers(1, 4))
            covered = round(float(rng.uniform(38, 48)) * bedrooms + 10, 1)
            unit_id, price = str(next(next_id)), int(round(covered * level * float(rng.lognormal(0, 0.03)), -3))
            units.append({'project_listing_id': lid, 'unit_id': unit_id,
                          'unit_type': 'Local Comercial' if k == 0 else 'Apartamento', 'price_usd': price,
                          'area_total_m2': round(covered * 1.1, 1), 'area_covered_m2': covered, 'bedrooms': bedrooms,
                          'bathrooms': bedrooms, 'half_bathrooms': 1, 'parking_spaces': 1, 'age_label': 'En construcción'})
            add_page(unit_id, base | {'bedrooms': bedrooms, 'covered': covered}, exact, describe(rng, base | {
                'bedrooms': bedrooms, 'covered': covered}, price))

    # Listings that the cleaning must remove, one group per rule.
    for title, price, text in [('Casa en arriendo', 180_000, None), ('Terreno plano en venta', 150_000, None),
                               ('Casa en venta', 1_200, 'Hermosa casa.'), ('Casas desde $ 150.000', 150_000, None),
                               ('Venta de derechos y acciones de una casa', 90_000, None),
                               ('Casa en venta', 200_000, 'Hermosa casa. Precio de venta $320.000.'),
                               ('Casas en venta', 390_000, 'Se venden dos casas en un mismo terreno.')]:
        for _ in range(3):
            publish(make_home(rng) | {'type': 'house'}, price, title, text)

    OUT.mkdir(parents=True, exist_ok=True)
    for name, rows in (('cards', cards), ('details', details), ('units', units), ('third_pass', third)):
        pd.DataFrame(rows).to_csv(OUT / f'portal_a_{name}.csv', index=False, lineterminator='\n')
        print(f'portal_a_{name}.csv: {len(rows)} rows')


if __name__ == '__main__':
    main()
