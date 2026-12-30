"""Records what the guide shows: runs cells of the report on the synthetic sample, without modifying them, and notes which
variables are born or change after each line.

    python guide/record.py

It writes guide/data/: memory.json (variables line by line), run.json (homes, test predictions and the focus home),
neighbors.json, ad.json (an invented listing read by the rules of src/description.py) and facts.json (the figures quoted by the texts, so that no figure of the sample is written by hand). It refuses any other dataset.
"""
import ast
import contextlib
import io
import json
import re
import sys
import warnings
from pathlib import Path

import matplotlib
import numpy as np
import optuna
import pandas as pd

warnings.filterwarnings('ignore')
matplotlib.use('Agg')
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / 'src'))
import description  # noqa: E402
from paths import DATA, TEST_FILE  # noqa: E402

if DATA != ROOT / 'data' / 'sample':
    raise SystemExit('The guide is public: it is recorded only with the synthetic sample. Unset HOUSE_PRICES_DATA.')

CELLS = json.loads((ROOT / 'notebooks' / '02_report.ipynb').read_text(encoding='utf-8'))['cells']
SRC = [''.join(c['source']) for c in CELLS]
FOCUS = 254                      # the invented home that the guide follows
RECORDED = [2, 3, 4, 8, 11, 13, 16, 19, 22, 29, 31, 33, 35, 37, 39, 43, 45, 47, 50, 53, 55, 58, 59, 66, 69, 70, 72, 75, 81, 82, 84, 87, 90, 94]
STUDIES = {'XGBoost': 'xgboost', 'Random Forest': 'random_forest'}            # the Optuna searches of E25
STAGES = [1, 10, 25, 50, 100, 200, 300, 400, 500, 600, 700, 800, 900, 1000]      # trees added by XGBoost
SECTORS, TYPES = ['cumbaya', 'tumbaco', 'puembo'], ['house', 'apartment']


def text(v):
    if v is None or (isinstance(v, (float, np.floating)) and np.isnan(v)):
        return 'NaN'
    if isinstance(v, (float, np.floating)):
        return f'{v:.6g}' if abs(v) < 1e6 else f'{v:.0f}'
    return str(v)[:40]


def shown(n):
    return [i for i in dict.fromkeys([0, 1, 2] + ([FOCUS] if n == N_TRAIN else [])) if i < n]


def snapshot(v):
    """Summary of a value: type, shape and a few real cells."""
    kind = type(v).__name__
    if isinstance(v, pd.DataFrame):
        cols = list(v.columns) if v.shape[1] <= 7 else [*v.columns[:3], *v.columns[-4:]]
        return {'type': kind, 'shape': f'{v.shape[0]} × {v.shape[1]}', 'cols': [str(c) for c in cols], 'more': v.shape[1] - len(cols),
                'rows': [[text(v.index[i])] + [text(v[c].iloc[i]) for c in cols] for i in shown(len(v))]}
    if isinstance(v, pd.Series):
        return {'type': kind, 'shape': str(len(v)), 'cols': [str(v.name or 'value')],
                'rows': [[text(v.index[i]), text(v.iloc[i])] for i in shown(len(v))]}
    if isinstance(v, np.ndarray) and v.ndim == 2:
        k = min(v.shape[1], 6)
        return {'type': kind, 'shape': ' × '.join(map(str, v.shape)), 'cols': [str(j) for j in range(k)], 'more': v.shape[1] - k,
                'rows': [[str(i)] + [text(x) for x in v[i, :k]] for i in shown(len(v))]}
    if isinstance(v, np.ndarray) and v.ndim == 1:
        return {'type': kind, 'shape': str(len(v)), 'cols': [str(v.dtype)], 'rows': [[str(i), text(v[i])] for i in shown(len(v))]}
    if isinstance(v, (list, tuple)):
        if v and isinstance(v[0], tuple) and isinstance(v[0][0], np.ndarray):
            return {'type': kind, 'shape': str(len(v)), 'cols': ['train', 'validate'],
                    'rows': [[str(i), f'{len(a)} positions', f'{len(b)} positions'] for i, (a, b) in enumerate(v[:4])]}
        return {'type': kind, 'shape': str(len(v)), 'text': '[' + ', '.join(text(x) for x in v[:12]) + (', …' if len(v) > 12 else '') + ']'}
    if isinstance(v, dict):
        return {'type': kind, 'shape': str(len(v)), 'text': ', '.join(map(str, list(v)[:8]))}
    if isinstance(v, (int, float, str, bool, np.generic)) or v is None:
        return {'type': kind, 'text': text(v)}
    return {'type': kind, 'text': re.sub(r'<[\w.]+\.(\w+) object at 0x\w+>', r'\1 object', re.sub(r'\s+', ' ', repr(v)))[:160]}


def variables(frame):
    out = {}
    for k, v in frame.f_locals.items():
        if k.startswith('_') or k == 'display' or (callable(v) and not hasattr(v, 'get_params')) or type(v).__name__ == 'module' or isinstance(v, Path):
            continue
        if k == 'self':
            out.update({'self.' + a: snapshot(b) for a, b in vars(v).items()})
        else:
            out[k] = snapshot(v)
    return out


class Recorder:
    """Follows one cell line by line. `interest` chooses which turn of a loop is kept."""

    def __init__(self, cell, interest=None):
        self.file, self.interest = f'<cell{cell}>', interest
        self.lines, self.seen, self.before, self.start = {}, set(), {}, {}
        for n in ast.walk(ast.parse(SRC[cell])):
            if isinstance(n, ast.stmt):
                end = n.body[0].lineno - 1 if getattr(n, 'body', None) else n.end_lineno
                for line in range(n.lineno, end + 1):
                    self.start[line] = max(self.start.get(line, 0), n.lineno)

    def trace(self, frame, event, arg):
        if frame.f_code.co_filename != self.file or frame.f_code.co_name in ('<listcomp>', '<genexpr>', '<lambda>', '<dictcomp>'):
            return None
        key = id(frame)
        if event == 'call':
            if frame.f_code.co_name != '<module>':
                self.before[key] = (frame.f_lineno, {})
        elif event in ('line', 'return'):
            last = self.before.get(key)
            line = last and self.start.get(last[0], last[0])
            if last is None or line not in self.seen or (self.interest and self.interest(frame.f_locals)):
                now = variables(frame)
                if last:
                    self.seen.add(line)
                    self.lines[line] = {'changes': {k: v for k, v in now.items() if last[1].get(k) != v}, 'alive': list(now)}
                    if event == 'return' and arg is not None:
                        self.lines[line]['returns'] = snapshot(arg)
                self.before[key] = (frame.f_lineno, now)
            else:
                self.before[key] = (frame.f_lineno, last[1])
        return self.trace

    def run(self, code, space, file=None):
        compiled = compile(code, file or self.file, 'exec')
        sys.settrace(self.trace)
        try:
            exec(compiled, space)
        finally:
            sys.settrace(None)
        return self


E = {'__name__': '__main__', 'display': lambda *a: None}
N_TRAIN, memory = -1, {}
for cell in RECORDED:
    if cell == 31:
        N_TRAIN = len(E['X'])
    with contextlib.redirect_stdout(io.StringIO()):
        memory[cell] = Recorder(cell).run(SRC[cell], E).lines
    if cell == 33:                # inside the class: training with every home, then prediction in the first partition
        inside = Recorder(33, interest=lambda v: v.get('row') == FOCUS)
        inside.run('step_ = NeighborsPriceM2(k=10); step_.fit_transform(X, np.log(y))', E, '<call>')
        train, E['val_'] = E['FOLDS'][0]
        E['v_'] = E['NeighborsPriceM2'](k=10).fit(E['X'].iloc[train], np.log(E['y'].iloc[train]))
        for code in ('v_.transform(X.iloc[val_])', 'step_.get_feature_names_out(list(X.columns))'):
            for line, d in Recorder(33).run(code, E, '<call>').lines.items():
                inside.lines.setdefault(line, d)
        memory[33] = inside.lines
    if cell == 37:
        memory[37].update(Recorder(37).run('build(XGBOOST, percentile=70)', E, '<call>').lines)

X, y, df = E['X'], E['y'], E['df']
# The t-SNE maps of the report (cell 26), computed on the sample and scaled to 0..1.
exec(SRC[26].split('matrix =')[0], E)
matrix = E['prepare_tsne'].fit_transform(df)
maps = {}
for perplexity in (5, 30, 50):
    Z = E['TSNE'](n_components=2, perplexity=perplexity, random_state=E['SEED'], init='pca').fit_transform(matrix)
    maps[perplexity] = ((Z - Z.min(0)) / (Z.max(0) - Z.min(0))).round(4).tolist()
tsne = {'quartile': [int(q) for q in pd.qcut(df['price_usd'], q=4, labels=False)], 'maps': maps}
area = X['area_covered_m2'].fillna(X['area_m2'])
code = {g: i for i, g in enumerate(X['group_id'].unique())}
located = np.flatnonzero(X['latitude'].notna() & (area > 0))
_, near = E['step_'].tree_.query(np.radians(X.loc[located, ['latitude', 'longitude']].to_numpy(float)), k=18)
before, after = np.exp(E['before']), np.exp(E['after'])
changed = np.flatnonzero(E['changed'])


def number(v, n=3):
    return None if pd.isna(v) else round(float(v), n)


neighbors = {
    'homes': [[int(i), number(X['latitude'][i], 5), number(X['longitude'][i], 5), int(y[i]), float(area[i]), code[X['group_id'][i]],
               SECTORS.index(X['sector'][i]), TYPES.index(X['property_type'][i]), number(X['bedrooms'][i]), number(X['bathrooms'][i])]
              for i in located],
    'value': {int(i): round(float(v), 2) for i, v in before.dropna().items()},
    'x100': int(E['i']), 'changed': [[int(i), round(float(before[i])), round(float(after[i]))] for i in changed],
    'candidates': {int(i): [int(located[q]) for q in row] for i, row in zip(located, near)}}

# The focus home inside the partition where it validates: the model saw neither it nor its project.
turn = next(i for i, (_, v) in enumerate(E['FOLDS'][:10]) if FOCUS in v)
train, _ = E['FOLDS'][turn]
one = X.iloc[[FOCUS]]
passed = {}
for name in ('XGBoost', 'Random Forest'):
    steps = E['clone'](E['MODELS'][name]).fit(X.iloc[train], y.iloc[train]).regressor_.named_steps
    a = steps['neighbors'].transform(one)
    b = steps['prepare'].transform(a)
    passed[name] = (steps, a, b, float(steps['model'].predict(steps['filter'].transform(b))[0]))
steps, a, b, log_xgb = passed['XGBoost']
# What each tree of the forest says about the focus home, and XGBoost's answer as its trees are added.
forest_steps, _, prepared_for_forest, _ = passed['Random Forest']
filtered = forest_steps['filter'].transform(prepared_for_forest)
votes = [round(float(tree.predict(filtered)[0]), 4) for tree in forest_steps['model'].estimators_]
filtered = steps['filter'].transform(b)
staged = [round(float(steps['model'].predict(filtered, iteration_range=(0, k))[0]), 4) for k in STAGES]
support = steps['filter'].get_support()
focus = {'turn': turn, 'price': float(y[FOCUS]), 'names': list(steps['prepare'].get_feature_names_out()), 'passes': support.tolist(),
         'neighbors': float(a['neighbors_price_m2'].iloc[0]), 'prepared': [round(float(v), 4) for v in b[0]],
         'latitude': number(X['latitude'][FOCUS], 5), 'longitude': number(X['longitude'][FOCUS], 5),
         'xgb': log_xgb, 'forest': passed['Random Forest'][3],
         'votes': votes, 'stages': STAGES, 'staged': staged}
# The test of the sample: the final model, trained with every training home, on homes it never saw.
test = pd.read_csv(DATA / 'processed' / TEST_FILE)
final = E['clone'](E['MODELS']['XGBoost']).fit(X, y)
predicted = final.predict(test[X.columns].astype({'is_project_unit': float, 'group_id': str}))
tested = [[int(a), int(round(b)), TYPES.index(t), SECTORS.index(c)]
          for a, b, t, c in zip(test['price_usd'], predicted, test['property_type'], test['sector'])]
run = {'test': tested, 'focus': focus, 'i': FOCUS, 'keywords': [c[5:] for c in E['KEYWORDS']],
       'homes': [[int(y[i]), SECTORS.index(X['sector'][i]), TYPES.index(X['property_type'][i]), number(X['area_m2'][i]), number(X['area_covered_m2'][i]),
                  number(X['bedrooms'][i]), number(X['bathrooms'][i]), number(X['parking_spaces'][i]), number(X['age_years'][i]), code[X['group_id'][i]],
                  int(X['is_project_unit'][i]), ''.join('?' if pd.isna(X[c][i]) else str(int(X[c][i])) for c in E['KEYWORDS']),
                  number(X['latitude'][i], 5), number(X['longitude'][i], 5)]
                 for i in range(len(X))]}

own = X['group_id'] == X['group_id'][FOCUS]
cand = neighbors['candidates'][FOCUS]
excluded = sum(bool(own[c]) for c in cand)
inside_ = E['step_']
first = int(E['i'])                  # the home of the "price times 100" check
no_covered = int(np.flatnonzero(X['area_covered_m2'].isna() & X['area_m2'].notna())[0])
n = lambda v, d=0: f'{v:,.{d}f}'.replace(',', ' ')  # noqa: E731
facts = {
    'focus': FOCUS, 'n': n(len(X)), 'groups': n(len(code)), 'cols': X.shape[1], 'predictors': X.shape[1] - 3,
    'located': n(len(located)), 'with_coord': n(int(X['latitude'].notna().sum())), 'no_coord': n(int(X['latitude'].isna().sum())),
    'no_coord_pct': n(100 * X['latitude'].isna().mean()), 'validation': len(E['FOLDS'][0][1]), 'no_covered': no_covered,
    'no_covered_area': n(area[no_covered], 1), 'p1_log': f'{inside_.price_m2_[0]:.3f}', 'p1': n(np.exp(inside_.price_m2_[0])),
    'fold_located': n(len(E['v_'].price_m2_)), 'excluded': excluded, 'siblings': excluded - 1, 'left': 18 - excluded,
    'focus_log': f'{E["before"][FOCUS]:.3f}', 'focus_m2': n(before[FOCUS]), 'focus_own_m2': n(y[FOCUS] / area[FOCUS]), 'focus_price': n(y[FOCUS]),
    'focus_area': n(X['area_m2'][FOCUS], 1), 'focus_covered': n(X['area_covered_m2'][FOCUS], 1),
    'x100': first, 'x100_price': n(y[first]), 'x100_big': n(y[first] * 100), 'x100_log': f'{E["before"][first]:.3f}', 'x100_m2': n(before[first]),
    'x100_type': X['property_type'][first], 'x100_changed': len(changed), 'first_log': text(E['before'].iloc[0]),
    'prepared': len(support), 'kept': int(support.sum()), 'dropped': int((~support).sum()),
    'flags': sum('missingindicator' in c for c in focus['names']), 'turn': turn + 1}
assert E['before'][first] == E['after'][first], 'the price of a home reached its own variable'
# An invented listing, in Spanish as the real ones, read by the project's own rules.
AD = ('Casa de estilo moderno dentro de urbanización cerrada, muy cerca a la vía principal. Terreno de 520 m2, 240 m2 de '
      'construcción, 4 dormitorios cada uno con su baño. Amplio estudio con vista. Porche con BBQ, baño de servicio, 18 años de '
      'construida. $94 de alícuota mensual. 2 parqueaderos cubiertos y muy buen jardín plano. Precio de venta: $390.000')
read = description.process(AD)
ad = {'text': AD, 'clean': read['clean_description'], **{k: number(v) for k, v in read.items() if k.startswith('desc_')}}
# The trials of the Optuna searches (E25), from the published studies: number, validation MAPE and settings.
optuna.logging.set_verbosity(optuna.logging.ERROR)
searches = {}
for name, file in STUDIES.items():
    study = optuna.load_study(study_name=None, storage=f'sqlite:///{(ROOT / "results" / f"optuna_{file}_final_model_2026-12-10.db").as_posix()}')
    searches[name] = [[t.number, round(t.value, 3), {k: round(v, 5) if isinstance(v, float) else v for k, v in t.params.items()}]
                      for t in study.trials if t.value is not None]
for name, value in (('searches', searches), ('tsne', tsne), ('ad', ad), ('memory', memory), ('run', run), ('neighbors', neighbors), ('facts', facts)):
    (HERE / 'data' / f'{name}.json').write_text(json.dumps(value, ensure_ascii=False, separators=(',', ':')), encoding='utf-8', newline='\n')
print(json.dumps(facts, ensure_ascii=False, indent=0))
print('XGBoost', round(np.exp(log_xgb)), 'forest', round(np.exp(passed['Random Forest'][3])), 'real', y[FOCUS])
