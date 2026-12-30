"""Reassess every fixed benchmark cloud with the extra ideal design."""
import argparse
from collections import Counter
import csv
import gzip
import json

from .benchmark import HERE, require
from . import programmed, solver


def run(write=False):
    archive = json.loads(gzip.decompress((HERE/'receipts.json.gz').read_bytes()))
    with (HERE/'results.csv').open(newline='', encoding='utf-8') as stream:
        cases = list(csv.DictReader(stream))
    require(set(archive) == {r['case'] for r in cases}, 'inventory mismatch')
    decisions, summary = {}, []
    for row in cases:
        name = row['case']
        pts = solver.load(HERE/'scans'/(name+'.csv'))
        e = row['tolerance_mm']
        old = archive[name]['decision']
        result = solver.extend(pts, e, old)
        require(solver.replay(pts, e, result, model='extended'), name+' union replay')
        witness = result['witness']
        kind = witness['kind'] if witness else ''
        if kind == programmed.KIND:
            require(not solver.replay(pts, e, result), 'model separation')
        if result['status'] == 'NO':
            require(result['exclusion']['kind'] in
                    {'disconnected_disks', 'diameter_3', 'enclosure_3'},
                    'motion-dependent rejection')
        decisions[name] = result
        summary.append(dict(case=name, constant=old['status'], extended=result['status'],
                            lower=result['lower_count'] or '', upper=result['upper_count'] or '',
                            witness=kind))
    path = HERE/'extended.json.gz'
    table = HERE/'extended.csv'
    if write:
        body = json.dumps(decisions, sort_keys=True, separators=(',', ':')).encode()
        path.write_bytes(gzip.compress(body, mtime=0))
        with table.open('w', newline='', encoding='utf-8') as stream:
            w = csv.DictWriter(stream, fieldnames=summary[0], lineterminator='\n')
            w.writeheader()
            w.writerows(summary)
    else:
        saved = json.loads(gzip.decompress(path.read_bytes()))
        require(solver.encode(saved) == solver.encode(decisions), 'receipt mismatch')
        with table.open(newline='', encoding='utf-8') as stream:
            require(list(csv.DictReader(stream)) ==
                    [{k: str(v) for k, v in r.items()} for r in summary], 'table mismatch')
    print('Extended', len(summary), dict(Counter(r['extended'] for r in summary)))
    print('Theorem only', [r['case'] for r in summary if r['witness'] == programmed.KIND])
    return summary


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--write', action='store_true')
    run(ap.parse_args().write)
