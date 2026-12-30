"""Every script compiles (a syntax error fails here), and the example prices a home."""
import ast
import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize('path', sorted([*ROOT.glob('experiments/*.py'), *ROOT.glob('src/*.py'), *ROOT.glob('examples/*.py')]), ids=lambda r: r.name)
def test_compiles(path):
    ast.parse(path.read_text(encoding='utf-8'), filename=str(path))


def test_the_example_prices_a_home(capsys):
    spec = importlib.util.spec_from_file_location('price_a_home', ROOT / 'examples' / 'price_a_home.py')
    example = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(example)
    price, low, high = example.estimate(example.home(example.arguments([])))
    assert 30_000 < low < price < high < 3_000_000
