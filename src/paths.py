"""Where everything is read from and written to. No other file of the project contains a path.

- Data: the synthetic sample in `data/sample/`, unless the HOUSE_PRICES_DATA environment variable points to another folder
  with the same layout. The published results come from the private dataset, which is not distributed (docs/data_collection.md).
- Results: experiments write to `outputs/` (or EXPERIMENTS_OUT). When one needs the result of a previous experiment it takes
  the one in `outputs/` and, if that has not been run, the published one in `results/`.
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get('HOUSE_PRICES_DATA', ROOT / 'data' / 'sample'))
OUT = Path(os.environ.get('EXPERIMENTS_OUT', ROOT / 'outputs'))
RESULTS = ROOT / 'results'
OUT.mkdir(parents=True, exist_ok=True)     # a fresh clone does not have it

VERSION = '2026-12-10'                # current dataset
PREVIOUS_VERSION = '2026-12-06'       # previous dataset, with three portals
TRAIN_FILE = f'train_{VERSION}.csv'
TEST_FILE = f'test_{VERSION}.csv'

# Fixed order of the one-hot columns: XGBoost and Random Forest sample columns by position, so the order changes the numbers.
CATEGORY_ORDER = [['cumbaya', 'puembo', 'tumbaco'], ['house', 'apartment']]


# The report writes its figures and numbers to outputs/. With HOUSE_PRICES_PUBLISH=1, on the private data,
# it replaces the published ones: results/report.json and docs/figures/.
PUBLISH = os.environ.get('HOUSE_PRICES_PUBLISH') == '1'
if PUBLISH and DATA == ROOT / 'data' / 'sample':
    raise SystemExit('HOUSE_PRICES_PUBLISH=1 needs the private data: the sample never replaces the published figures.')
REPORT_FILE = (RESULTS if PUBLISH else OUT) / 'report.json'
FIGURES = ROOT / 'docs' / 'figures' if PUBLISH else OUT / 'figures'


def saved(name):
    """Path of a saved result: the one produced on this machine or, if there is none, the published one."""
    return next((p for p in (OUT / name, RESULTS / name) if p.exists()), OUT / name)


def private(*parts):
    """Path of a file that only the private dataset has. Without it, the experiment stops and says why."""
    path = DATA.joinpath(*parts)
    if not path.exists():
        raise SystemExit(f'This experiment needs {"/".join(parts)}, which is part of the private dataset and has no synthetic '
                         'version. Its published result is in results/ and is explained in docs/experiments.md.')
    return path
