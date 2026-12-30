"""Regenerate, solve and independently replay the bounded synthetic suite."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from fractions import Fraction as Q
import gzip
import json
from pathlib import Path

from research.full18.window_inverse_2026_12_22 import verify
from . import generate, solver


HERE = Path(__file__).resolve().parent


def require(condition, detail):
    if not condition:
        raise ArithmeticError(detail)


def sources(points, e, design):
    """Check the original scanner against all points and all times."""
    x, y = map(Q, design['shift'])
    p = [(Q(a)-x, Q(b)-y) for a, b in points]
    hardware = list(map(Q, design['settings']))
    proof = verify.certify(p, e, hardware, design['duration'])
    if not proof:
        raise ArithmeticError('source scanner does not verify')
    active = sum(r > 0 and n > 1 for r, n in zip(hardware[3:6], hardware[9:12]))
    require(active == design['active'], 'wrong source count')
    return proof


def independent_lower(points, e):
    """Separate Cartesian width test, without invoking the inverse solver."""
    x, y = zip(*((Q(a), Q(b)) for a, b in points))
    span = max(max(x)-min(x), max(y)-min(y))-2*Q(e)
    return 3 if span > 190 else 2 if span > 94 else 1


def summarize(name, pts, e, design, exact, d, src):
    lo, hi = d['lower_count'], d['upper_count']
    active = design and design['active']
    if design:
        # A validated generating scanner always supplies an upper bound,
        # never a lower bound or a minimum by itself.
        floor = independent_lower(pts, e)
        require(lo is not None and lo <= active, name+' contradicts a source')
        if hi is not None:
            require(hi >= floor, name+' contradicts projected width')
        if active == floor:
            exact = active
    if exact == 'NO':
        require(d['status'] == 'NO', name+' missed known impossible case')
    elif exact:
        require(lo is not None and lo <= exact and (hi is None or hi >= exact),
                name+' incorrect bounds')
    w = d['witness']
    upper = w and w.get('upper_mm')
    return dict(case=name, rows=len(pts), unique=len(set(map(tuple, pts))), tolerance_mm=e,
                source_count=active, reference_minimum=exact,
                status=d['status'], lower=lo, upper=hi,
                exclusion=(d['exclusion'] or {}).get('kind'),
                scan_upper_mm=upper, original_upper_mm=src and src['upper_mm'])


def run(write=False):
    cases = generate.scenarios()
    root = HERE/'scans'
    if write:
        root.mkdir(exist_ok=True)
        archive = {}
    else:
        archive = json.loads(gzip.decompress((HERE/'receipts.json.gz').read_bytes()))
        require(set(archive) == set(cases), 'incorrect case inventory')
    rows = []
    for name, (pts, e, design, exact) in cases.items():
        path = root/(name+'.csv')
        if write:
            with path.open('w', newline='', encoding='utf-8') as stream:
                writer = csv.writer(stream, lineterminator='\n')
                writer.writerow(['x_mm', 'y_mm'])
                writer.writerows(pts)
        # Read the exact file that a user can pass to the CLI.
        p = solver.load(path)
        require(p == pts, name+' altered scan')
        if write:
            result = solver.recover(p, e)
        else:
            result = archive[name]['decision']
        # All hidden design and reference checks take place after the solve.
        require(solver.replay(p, e, result), name+' failed inverse replay')
        src = sources(p, e, design) if design else None
        record = dict(decision=result, original=design, original_proof=src)
        if write:
            archive[name] = record
        else:
            require(solver.encode(record) == solver.encode(archive[name]), name+' failed source replay')
        row = summarize(name, p, e, design, exact, result, src)
        print(name, row['status'], row['lower'], row['upper'], flush=True)
        rows.append(row)
    if write:
        raw = json.dumps(archive, sort_keys=True, separators=(',', ':')).encode('utf-8')
        (HERE/'receipts.json.gz').write_bytes(gzip.compress(raw, mtime=0))
        with (HERE/'results.csv').open('w', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)
    else:
        with (HERE/'results.csv').open(newline='', encoding='utf-8') as stream:
            expected = list(csv.DictReader(stream))
        require(expected == [{k: str(v) if v is not None else '' for k, v in row.items()}
                             for row in rows], 'results table mismatch')
    for label, seq in [('all', rows), ('motor', [r for r in rows if r['source_count']])]:
        print(label, len(seq), sum(r['rows'] for r in seq), 'rows',
              dict(Counter(r['status'] for r in seq)),
              'minimums', dict(Counter(r['upper'] for r in seq if r['status'] == 'MINIMUM')))
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write', action='store_true', help='regenerate scans and solve again')
    run(parser.parse_args().write)
