"""Tests of the description processing (src/description.py). They need no data: they use example phrases written the
way advertisers write them, in Spanish, because Spanish is what the module reads.
Run with: python -m pytest -q tests/test_description.py"""
import math

import pytest

from description import to_number, areas, normalize_text, other_fields, process, remove_price


def is_nan(x):
    return isinstance(x, float) and math.isnan(x)


@pytest.mark.parametrize("s, v", [("1.200", 1200), ("1,200", 1200), ("120,5", 120.5), ("120.50", 120.5),
                                  ("1.200,50", 1200.5), ("85", 85), ("12.500", 12500)])
def test_numbers(s, v):
    assert to_number(s) == v


def test_normalize_text():
    assert normalize_text("Área de CONSTRUCCIÓN: 360 m²&nbsp;") == "area de construccion: 360 m2"
    assert normalize_text(None) == "" and normalize_text(float("nan")) == ""


@pytest.mark.parametrize("text, built, land", [
    ("Casa de 360 m2 de construcción en un terreno de 800 m2", 360, 800),
    ("Área de construcción: 210 m². Área de terreno: 1.200 m²", 210, 1200),
    ("Terreno 800 m2 construcción 300 m2", 300, 800),
    ("cuenta con 250 metros cuadrados de construcción", 250, None),
    ("lote de 1,500 m2 con 180 m construidos", 180, 1500),
    ("área interna 95 m2, terraza de 20 m2", 95, None),
])
def test_areas(text, built, land):
    a = areas(normalize_text(text))
    assert (is_nan(a["built"]) if built is None else a["built"] == built)
    assert (is_nan(a["land"]) if land is None else a["land"] == land)


@pytest.mark.parametrize("text", [
    "a 200 m del parque central",                         # distance, no area label
    "departamentos desde 80 m2 hasta 120 m2 de construcción",  # range of a project
    "terreno de 5 m2",                                     # out of limits
])
def test_ignored_areas(text):
    a = areas(normalize_text(text))
    assert is_nan(a["built"]) and is_nan(a["land"])


def test_garden_is_not_built_area():
    a = areas(normalize_text("jardín privado de 150 m2"))
    assert a["garden"] == 150 and is_nan(a["built"])


def test_price_is_removed_and_fee_is_not_a_price():
    t = normalize_text("Precio: $350.000 negociables. Alícuota $180. Valor 420000 USD")
    clean = remove_price(t)
    assert "350" not in clean and "420000" not in clean
    assert other_fields(t)["hoa_fee"] == 180


def test_other_fields():
    r = other_fields(normalize_text("Casa de dos plantas, 3 parqueaderos, a estrenar"))
    assert r["floors"] == 2 and r["parking"] == 3 and r["years"] == 0
    assert other_fields(normalize_text("tiene 15 años de construida"))["years"] == 15


def test_process_columns():
    f = process("Hermosa casa con piscina, BBQ y vista panorámica. 300 m² de construcción. Precio $500.000")
    assert f["desc_pool"] == 1 and f["desc_bbq"] == 1 and f["desc_view"] == 1 and f["desc_gym"] == 0
    assert f["desc_area_built"] == 300
    assert "500" not in f["clean_description"]


@pytest.mark.parametrize("text, built, land, garden", [
    # Difficult cases found in the manual review (reworded).
    ("area total: 311,03 m2 area de construccion cubierta: 249.87 m2 area de construccion abierta: 61.16 m2",
     249.87, None, None),
    ("con un terreno de 628 m2 y una construccion moderna de 438 m2", 438, 628, None),
    ("185 m2 area de terreno 170 m2 area de construccion cubierta", 170, 185, None),
    ("95 m2 area habitable 51 m2 de jardin 11 m2 de terraza", 95, None, 51),
    ("bano social 22.70m2 jardin privado 2 parqueaderos", None, None, 22.70),
    ("326.36 m2 construccion 175.50 m2 construccion abierta total 501.86 m2", 326.36, None, None),
    ("247,67 m2 de area interior * 20,51 m2 de terraza", 247.67, None, None),
    ("125 m2s de jardin mas 70 m2 de parqueos", None, None, 125),
    ("terreno 2.700 m2 construc. 525 m2 incluye garajes", 525, 2700, None),
])
def test_areas_from_manual_review(text, built, land, garden):
    a = areas(normalize_text(text))
    for key, expected in (("built", built), ("land", land), ("garden", garden)):
        assert is_nan(a[key]) if expected is None else a[key] == expected, (key, a)


def test_other_fields_from_manual_review():
    assert other_fields(normalize_text("2 garages antigüedad: 25 años alícuota: $250"))["years"] == 25
    assert other_fields(normalize_text("residencia moderna por estrenar"))["years"] == 0
    assert math.isnan(other_fields(normalize_text("edificio familiar de 3 pisos"))["floors"])
    assert other_fields(normalize_text("alícuota increíble: disfruta por una alícuota de solo $70."))["hoa_fee"] == 70


from description import single_price


@pytest.mark.parametrize("text, price", [
    # More difficult cases (reworded).
    ("500 metros de terreno 400 metros de construccion $570.000 negociables", 570000),
    ("terraza: 60.90mts2 precio $160mil negociables", 160000),
    ("valor de venta: usd320.000,00 negociables.", 320000),
    ("precio de venta: usd 590.000 una residencia excepcional", 590000),
    ("Precio $350.000. Precio: $350.000 negociable", 350000),                  # the same figure twice
    ("tiene una hipoteca con el biess aproximadamente de $ 130.000 dolares", None),
    ("canchas de tenis precio desde 220.000 usd", None),
    ("alicuota: $125 mensuales", None),
    ("reserva con $20.000 y el saldo a convenir", None),
    ("casa A $250.000, casa B $310.000", None),                               # two different prices
])
def test_single_price(text, price):
    v = single_price(text)
    assert is_nan(v) if price is None else v == price
