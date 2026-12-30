"""Location features that do not use prices: land value from the municipal registry and OpenStreetMap distances.

- Land value zones (Municipality of Quito, 2026-2027, public service): the polygon that contains the home gives
  `land_value_m2`, the land value per m² set by the registry.
- OpenStreetMap: distance in km to the nearest main road (trunk or primary), mall, supermarket, school, university,
  hospital or clinic and park, and how many schools and supermarkets there are within 1 km.
Since they do not depend on the price of any home, they are computed once for all of them (training and test) without
leakage. A home without coordinates gets NaN.
"""
import json

import numpy as np
import pandas as pd
from matplotlib.path import Path as Trace
from sklearn.neighbors import BallTree

EARTH_RADIUS_KM = 6371.0
CATEGORIES = {'main_road': ('highway', {'trunk', 'primary', 'motorway'}), 'mall': ('shop', {'mall'}),
              'supermarket': ('shop', {'supermarket'}), 'school': ('amenity', {'school'}),
              'university': ('amenity', {'university'}), 'health': ('amenity', {'hospital', 'clinic'}),
              'park': ('leisure', {'park'})}


def _polygons(geojson):
    """(path of the outer ring, properties) per polygon, in (longitude, latitude)."""
    for f in geojson['features']:
        g = f['geometry']
        parts = g['coordinates'] if g['type'] == 'MultiPolygon' else [g['coordinates']]
        for rings in parts:
            yield Trace(np.asarray(rings[0])[:, :2]), f['properties']


def land_value(lat, lon, geojson):
    """Land value per m² (USD) and name of the zone that contains each point."""
    points = np.column_stack([lon, lat])
    value = np.full(len(points), np.nan)
    name = np.full(len(points), None, dtype=object)
    ok = ~np.isnan(points).any(axis=1)
    for trace, props in _polygons(geojson):
        inside = ok & np.isnan(value) & trace.contains_points(np.nan_to_num(points))
        value[inside] = props.get('valor_m2') if props.get('valor_m2') is not None else np.nan
        name[inside] = props.get('nom_aiva')
    return value, name


def _osm_points(osm):
    """Coordinates (lat, lon) of each category: the nodes of the roads and the centre of the other elements."""
    points = {c: [] for c in CATEGORIES}
    for e in osm['elements']:
        tags = e.get('tags', {})
        for category, (key, values) in CATEGORIES.items():
            if tags.get(key) in values:
                if category == 'main_road' and 'geometry' in e:
                    points[category] += [(p['lat'], p['lon']) for p in e['geometry']]
                elif 'center' in e:
                    points[category].append((e['center']['lat'], e['center']['lon']))
                elif 'lat' in e:
                    points[category].append((e['lat'], e['lon']))
    return {c: np.radians(np.asarray(v)) for c, v in points.items() if v}


def location_features(lat, lon, zones_geojson, osm_json):
    lat, lon = np.asarray(lat, float), np.asarray(lon, float)
    output = pd.DataFrame(index=range(len(lat)))
    output['land_value_m2'], output['land_zone_name'] = land_value(lat, lon, zones_geojson)
    ok = ~np.isnan(lat) & ~np.isnan(lon)
    query_points = np.radians(np.column_stack([lat[ok], lon[ok]]))
    for category, pts in _osm_points(osm_json).items():
        tree = BallTree(pts, metric='haversine')
        distance = np.full(len(lat), np.nan)
        distance[ok] = tree.query(query_points, k=1)[0][:, 0] * EARTH_RADIUS_KM
        output[f'km_{category}'] = distance
        if category in ('school', 'supermarket'):
            count = np.full(len(lat), np.nan)
            count[ok] = tree.query_radius(query_points, r=1.0 / EARTH_RADIUS_KM, count_only=True)
            output[f'n_{category}_1km'] = count
    return output


def load_external(zones_path, osm_path):
    with open(zones_path, encoding='utf-8') as a, open(osm_path, encoding='utf-8') as o:
        return json.load(a), json.load(o)
