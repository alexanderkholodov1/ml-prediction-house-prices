"""Builds docs/guide/index.html, a single page that works offline, from the texts, scripts and data of this folder.

The texts never carry a figure typed by hand when a file has it: {{=name}} is a figure of the invented sample, recorded by
record.py, and {{@name}} a figure of the real listings, taken from results/.

    python guide/build.py          (standard library only; the data comes from record.py)

It fails if a line of code has no explanation, a term has no definition, a link has no destination or a figure is unknown.
"""
import base64
import html
import json
import re
import sys
import tokenize
from io import StringIO
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = ROOT / 'docs' / 'guide' / 'index.html'
FACTS = json.loads((HERE / 'data' / 'facts.json').read_text(encoding='utf-8'))
failures = []


def result(name):
    return json.loads((ROOT / 'results' / name).read_text(encoding='utf-8'))


def spaced(v, d=0):
    return f'{v:,.{d}f}'.replace(',', ' ').replace('-', '−')


def real_figures():
    """Figures of the real listings that the texts quote, formatted."""
    report, cleaning = result('report.json'), result('cleaning_log_2026-12-10.json')
    cv, test = report['cross_validation'], report['test']
    xgb_cv, xgb_test = cv['XGBoost'], test['XGBoost · test']
    duel = report['xgboost_against_random_forest']['MAPE (%)']
    out = {
        'cards': spaced(cleaning['steps'][0]['before']), 'homes': spaced(cleaning['properties']),
        'train': spaced(cleaning['train']), 'test': spaced(cleaning['test']),
        'cv_mape': spaced(xgb_cv['MAPE (%)'], 1), 'cv_mape2': spaced(xgb_cv['MAPE (%)'], 2),
        'cv_mae': spaced(xgb_cv['MAE (USD)']), 'cv_rmse': spaced(xgb_cv['RMSE (USD)']), 'cv_r2': spaced(xgb_cv['R²'], 3),
        'rf_mape': spaced(cv['Random Forest']['MAPE (%)'], 1), 'wins': spaced(duel['partitions where XGBoost wins']),
        'test_mape': spaced(xgb_test['MAPE (%)'], 1), 'test_mape2': spaced(xgb_test['MAPE (%)'], 2),
        'test_mae': spaced(xgb_test['MAE (USD)']), 'test_rmse': spaced(xgb_test['RMSE (USD)']),
        'test_r2': spaced(xgb_test['R²'], 3), 'baseline_mape': spaced(test['Baseline · test']['MAPE (%)'], 1),
        'test_median_error': spaced(report['test_median_error'], 1), 'coverage': spaced(report['test_coverage']),
        'inputs': report['homes']['inputs'], 'kept': report['homes']['inputs_kept'],
        'median_price': spaced(report['composition']['train']['median price (USD)']),
        'similar': spaced(report['similar_homes_price_difference']['one_per_project']),
        'similar_group': spaced(report['similar_homes_price_difference']['group_id']),
    }
    third = cleaning['third_pass']
    folds = re.search(r'validation from (\d+) to (\d+) homes', (ROOT / 'notebooks' / '02_report.ipynb').read_text(encoding='utf-8'))
    out |= {'coordinates': spaced(third['coordinates']), 'land_areas': third['land_area'], 'floors': third['n_floors'],
            'covered_areas': third['covered_area'], 'area_conflicts': third['description_area_conflict'],
            'merged': spaced(-cleaning['steps'][-1]['change']),
            'train_groups': spaced(report['homes']['groups']),
            'test_share': spaced(100 * cleaning['test'] / cleaning['properties']),
            'val_min': folds[1], 'val_max': folds[2]}
    out['train_mape'] = spaced(result('e30_results_test.json')['train']['conservative']['mape'], 1)
    return {k: str(v) for k, v in out.items()}


REAL = real_figures()


def figure(m):
    known = REAL if m[1] == '@' else FACTS
    if m[2] not in known:
        failures.append(f'unknown figure: {m[1]}{m[2]}')
    return str(known.get(m[2], m[0]))


def read(path):
    """Text of a file, with each {{=name}} and {{@name}} replaced with its figure."""
    return re.sub(r'\{\{([=@])(\w+)\}\}', figure, (HERE / path).read_text(encoding='utf-8'))


# ---- terms: «key | Name | pattern» and fields c (short), f (formula), l (long), e (example), p (in this project)
TERMS = {}
for file in sorted((HERE / 'terms').glob('*.txt')):
    for block in re.split(r'^=== ', read(file), flags=re.M)[1:]:
        head, *rest = block.strip().split('\n')
        key, name, *pattern = [x.strip() for x in re.split(r' \|(?= |$)', head)]
        term, field = {'n': name}, None
        for r in rest:
            m = re.match(r'([cflep]): ?(.*)', r)
            if m:
                field = m[1]
                term[field] = m[2]
            elif r.strip():
                term[field] += ' ' + r.strip()
        term['l'] = ''.join(f'<p>{x}</p>' for x in term['l'].split(' // ')) if 'l' in term else ''
        if key in TERMS or 'c' not in term:
            failures.append(f'term repeated or without a short definition: {key}')
        if pattern:
            term['r'] = pattern[0]              # the page links every appearance by itself
        TERMS[key] = term


def link(s):
    def one(m):
        key, _, label = m[1].partition('|')
        if key not in TERMS:
            failures.append(f'undefined term: {key}')
            return label or key
        name = TERMS[key]['n']
        if ' ' not in name and name[1:].islower():      # inside a sentence, except for names such as BallTree
            name = name.lower()
        return f'<button class="t" data-t="{key}">{label or name}</button>'
    return re.sub(r'\[\[([a-z0-9_]+(?:\|[^\]]*)?)\]\]', one, s)


def bubbles(s):
    s = re.sub(r'\{\{q: (.+?) :: (.+?)\}\}', lambda m: f'<button class="question" data-bubble="{html.escape(link(m[2]))}">{m[1]}</button>', s, flags=re.S)
    return re.sub(r'\{\{note: (.+?)\}\}', lambda m: f'<button class="note" aria-label="Detail" data-bubble="{html.escape(link(m[1]))}">°</button>', s, flags=re.S)


# ---- code: guide/code/<cell>.txt explains, by line numbers, a cell of the report
CELLS, CODE = json.loads((ROOT / 'notebooks' / '02_report.ipynb').read_text(encoding='utf-8'))['cells'], {}
for file in sorted((HERE / 'code').glob('*.txt')):
    cell = int(file.stem)
    src = ''.join(CELLS[cell]['source']).splitlines()
    hidden = {n for n, s in enumerate(src, 1) if s.strip().startswith('#')}     # the guide shows the code without comments
    for t in tokenize.generate_tokens(StringIO('\n'.join(src) + '\n').readline):
        if t.type == tokenize.COMMENT and t.start[0] not in hidden:
            src[t.start[0] - 1] = src[t.start[0] - 1][:t.start[1]].rstrip()
    title, *blocks = re.split(r'^@ ', read(file), flags=re.M)
    steps = []
    for block in blocks:
        head, *rest = block.strip('\n').split('\n')
        numbers, _, name = head.partition(' ')
        lines = []
        for r in numbers.split(','):
            a, _, z = r.partition('-')
            lines += range(int(a), int(z or a) + 1)
        step = {'l': [x for x in lines if x not in hidden], 't': link(name), 'q': '', 'h': '', 'p': []}
        for r in rest:
            if r.startswith('p: '):
                a, _, d = r[3:].partition(' :: ')
                step['p'].append([a, link(d)])
            elif r.startswith('h: '):
                step['h'] = link(r[3:])
            elif r.startswith('hide: '):
                step['hide'] = r[6:].split(', ')
            elif r.strip():
                step['q'] += (' ' if step['q'] else '') + link(r.strip())
        steps.append(step)
    covered = {x for s in steps for x in s['l']}
    missing = [n for n, s in enumerate(src, 1) if s.strip() and n not in covered | hidden]
    if missing or max(covered) > len(src):
        failures.append(f'cell {cell}: lines without explanation {missing}, or explained beyond its end')
    CODE[cell] = {'src': src, 't': title.strip(), 'steps': steps, 'hidden': sorted(hidden)}

# ---- screens: sections/chNN.html is a chapter; the number of each screen (chapter.place) is computed here
parts, NUMBER = [], {}
for file in sorted((HERE / 'sections').glob('ch*.html')):
    chapter, place = str(int(file.stem[2:])), 0

    def numbered(m):
        global place
        place += 1
        NUMBER[m[1]] = f'{chapter}.{place}'
        return f'<section id="{m[1]}" data-chapter="{chapter}" data-n="{NUMBER[m[1]]}"'
    parts.append(re.sub(r'<section id="([\w-]+)"', numbered, read(file)))


def refer(s):                                   # [>id] links to a screen
    def one(m):
        if m[1] not in NUMBER:
            failures.append(f'broken reference: {m[1]}')
        return f'<a class="ref" href="#{m[1]}">screen {NUMBER.get(m[1])}</a>'
    return re.sub(r'\[>([\w-]+)\]', one, s)


def deep(o):
    return refer(o) if isinstance(o, str) else [deep(x) for x in o] if isinstance(o, list) else {k: deep(v) for k, v in o.items()} if isinstance(o, dict) else o


for c in CODE.values():
    c['steps'] = deep(c['steps'])
body = link(bubbles(refer('\n'.join(parts))))
cards = link(bubbles(refer(read(HERE / 'sections' / 'cards.html'))))
script = refer('\n'.join(read(p) for p in sorted((HERE / 'sections').glob('*.js'))))
link(script)
visuals, ids = re.findall(r"viz\('([\w-]+)'", script), re.findall(r'\bid="([\w-]+)"', body + cards)
failures += [f'repeated: {x}' for x in {*visuals, *ids} if visuals.count(x) > 1 or ids.count(x) > 1]
failures += [f'visual without code: {v}' for v in re.findall(r'data-v="([\w-]+)"', body + cards) if v not in visuals]
failures += [f'cell without explanation: {c}' for c in re.findall(r'data-(?:cell|code)="(\d+)"', body + cards) if int(c) not in CODE]
failures += [f'missing destination: {h}' for h in set(re.findall(r'href="#([\w-]+)"', body + script)) | set(re.findall(r'data-card="([\w-]+)"', body + cards)) if h not in ids]
unbroken = r'(?<=USD) (?=\d)|(?<=\d) (?=%)|(?<=\b\d) (?=\d{3}\b(?!px))|(?<=\b\d\d) (?=\d{3}\b)|(?<=\b\d{3}) (?=\d{3}\b)'
body, cards = re.sub(unbroken, '\u00a0', body), re.sub(unbroken, '\u00a0', cards)

def experiments():
    """Summaries of the saved experiment results, so the page does not carry every partition."""
    def compare(a, b):                           # difference a − b, with the corrected t of Nadeau and Bengio
        d = np.array(a) - np.array(b)
        t = d.mean() / np.sqrt((1 / len(d) + 1 / 9) * d.var(ddof=1))
        return {'difference': float(d.mean()), 'improved': float(100 * (d < 0).mean()),
                'p': float(2 * stats.t.sf(abs(t), len(d) - 1))}

    def box(v):
        return {'mape': float(np.mean(v['mape'])), 'mae': float(np.mean(v['mae'])), 'r2': float(np.mean(v['r2'])),
                'q': [float(q) for q in np.quantile(v['mape'], [.05, .25, .5, .75, .95])]}
    e21, e22 = result('e21_results.json')['results'], result('e22_results.json')['per_partition']
    e23, e24 = result('e23_results.json'), result('e24_results.json')
    e27, e28, e30 = result('e27_results.json'), result('e28_results.json'), result('e30_results.json')['validation']
    other = [(f'Weights in {m} (E23)', e23[f'{m} · tuned']['weighted'], e23[f'{m} · tuned']['unweighted']) for m in ('XGBoost', 'LightGBM')]
    other += [(f'Add {name} (E24)', e24[key], e24['Portal A only (E22)']) for name, key in (
        ('portal C', '+ Portal C'), ('portal B', '+ Portal B'), ('both', '+ Portals B and C'))]
    other += [('Weights + three models (E27)', e27['+ average with LightGBM and CatBoost'], e27['base']),
              ('All that + portal C (E27)', e27['+ Portal C rows'], e27['base'])]
    other += [(f'{name} (E28)', e28[key], e28['control']) for name, key in (
        ('Neighborhood of the address', '+ neighborhood from the address'), ('Latitude and longitude', '+ latitude and longitude'),
        ('Neighborhood and coordinates', '+ neighborhood and coordinates'), ('One model per sector', 'by sector'))]
    values = lambda v: v['mape'] if isinstance(v, dict) else v  # noqa: E731
    sophisticated = {k: compare(e30['sophisticated'][k], e30['conservative'][k]) for k in ('mape', 'mae', 'rmse')}
    return {'e21': {k: [v['mape'], float(np.std(v['per_fold']))] for k, v in e21.items()},
            'e22': {k: box(v) for k, v in e22.items()},
            'other': [{'name': n, 'mape': float(np.mean(values(a))), **compare(values(a), values(b))} for n, a, b in other],
            'e29': {k: result('e29_results.json')[k] for k in ('table', 'chosen', 'holdout')},
            'e30': {'means': {m: {k: float(np.mean(v)) for k, v in e30[m].items()} for m in e30}, 'tests': sophisticated}}


fonts = ''.join(f'@font-face{{font-family:"{n}";src:url(data:font/woff2;base64,{base64.b64encode((HERE / "fonts" / f).read_bytes()).decode()}) '
                f'format("woff2");font-weight:100 900;{x}}}' for n, f, x in [
                    ('Archivo', 'archivo-latin-standard-normal.woff2', 'font-stretch:62% 125%'),
                    ('JetBrains Mono', 'jetbrains-mono-latin-wght-normal.woff2', '')])
data = {p.stem: json.loads(p.read_text(encoding='utf-8')) for p in sorted((HERE / 'data').glob('*.json'))}
memory = data.pop('memory')
data['results'] = {'report': result('report.json'), 'cleaning': result('cleaning_log_2026-12-10.json'),
                   'config': result('final_config_2026-12-10.json'), 'sophisticated': result('e30_results_test.json'),
                   'checks': result('e31_results.json'), 'nested': result('e32_results.json')}
data['experiments'] = experiments()
data['references'] = [' '.join(e.split()) for e in re.split(r'\n\n(?=\[\d+\])', next(
    ''.join(c['source']) for c in CELLS if ''.join(c['source']).startswith('## 12. References')))[1:]]


def short(o):
    """Numbers to 12 significant digits, so that the built page is the same on every machine."""
    if isinstance(o, float):
        return float(f'{o:.12g}')
    if isinstance(o, dict):
        return {k: short(v) for k, v in o.items()}
    return [short(v) for v in o] if isinstance(o, (list, tuple)) else o


def dump(o):
    return json.dumps(short(o), ensure_ascii=False, separators=(',', ':')).replace('</', '<\\/')


page = read('shell.html').replace('/*CSS*/', fonts + read('base.css')).replace('<!--SCREENS-->', body).replace('<!--CARDS-->', cards).replace(
    '/*JS*/', f'const TERM={dump(TERMS)},CODE={dump(CODE)},MEM={dump(memory)},D={dump(data)};\n{read("base.js")}\n{script}\n'
    'mount(SCREENS[0]);linkAll();if(location.hash)setTimeout(()=>goTo(location.hash.slice(1)),60);')
if failures:
    sys.exit('\n'.join(f'FAILURE · {f}' for f in failures))
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(page, encoding='utf-8', newline='\n')
print(f'{OUT.relative_to(ROOT)}: {len(NUMBER)} screens, {len(TERMS)} terms, {len(CODE)} cells, {len(page) // 1024} KB')
