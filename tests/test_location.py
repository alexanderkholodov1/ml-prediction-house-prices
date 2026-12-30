"""Tests of src/location.py with a made-up polygon and made-up OpenStreetMap points."""

import numpy as np

from location import location_features

LAND_ZONES = {'features': [{'geometry': {'type': 'Polygon', 'coordinates': [[[-78.5, -0.3], [-78.4, -0.3], [-78.4, -0.2],
                                                                             [-78.5, -0.2], [-78.5, -0.3]]]},
                            'properties': {'valor_m2': 150.0, 'nom_aiva': 'zone A'}}]}
OSM = {'elements': [{'tags': {'highway': 'primary'}, 'geometry': [{'lat': -0.25, 'lon': -78.45}, {'lat': -0.25, 'lon': -78.44}]},
                    {'tags': {'amenity': 'school'}, 'lat': -0.25, 'lon': -78.45},
                    {'tags': {'shop': 'mall'}, 'center': {'lat': -0.20, 'lon': -78.45}}]}


def test_land_value_and_distances():
    v = location_features([-0.25, -0.10, np.nan], [-78.45, -78.45, np.nan], LAND_ZONES, OSM)
    assert v.loc[0, 'land_value_m2'] == 150.0 and v.loc[0, 'land_zone_name'] == 'zone A'
    assert np.isnan(v.loc[1, 'land_value_m2'])                   # outside the polygon
    assert v.loc[0, 'km_main_road'] < 0.01                   # on the road
    assert abs(v.loc[0, 'km_mall'] - 5.56) < 0.05    # 0.05° of latitude ≈ 5.56 km
    assert v.loc[0, 'n_school_1km'] == 1
    assert v.iloc[2].drop('land_zone_name').isna().all()            # no coordinates: all NaN
