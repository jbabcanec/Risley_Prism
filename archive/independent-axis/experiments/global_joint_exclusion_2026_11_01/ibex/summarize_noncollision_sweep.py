"""Exact-volume diagnostic of a bounded HC4 sweep; never promotes proof claims."""
from pathlib import Path
from fractions import Fraction as F
from collections import Counter
import argparse
import hashlib
import json

NAMES = ['N1','N2','N3','ax1','ax2','ax3','ay1','ay2','ay3','ng1','ng2','ng3',
         'dW','gap','beam_x','beam_y','source_x','source_y']


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--requests', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    requests = json.loads(args.requests.read_text())
    run = json.loads(args.run.read_text())
    log = args.run.with_suffix('.cover.jsonl')
    events = [json.loads(line) for line in log.read_text().splitlines()]
    initial = {cell['id']: cell for cell in requests['cells']}
    seen = set()
    closed = set()
    final = {cell['id']: cell['box'] for cell in run['result']['frontier']}
    assert len(initial) == len(requests['cells'])
    assert len(final) == len(run['result']['frontier'])
    for event in events:
        identity = event['id']
        assert identity in initial and identity not in seen
        seen.add(identity)
        assert event['input'] == initial[identity]['request_box']
        if event['empty']:
            assert event['action'] == 'excluded' and identity not in final
            closed.add(identity)
        elif event['action'] == 'accuracy_covered':
            assert identity not in final
            final[identity] = event['contracted']
        else:
            assert event['action'] == 'frontier' and final[identity] == event['contracted']
    assert set(final).isdisjoint(closed) and set(final) | closed == set(initial)
    changed = Counter()
    remaining = F(0)
    effective_volume = F(0)
    original_volume = F(0)
    ranks = []
    for identity, cell in initial.items():
        effective = [[F(x) for x in pair] for pair in cell['effective_box']]
        native = [[F(x) for x in pair] for pair in cell['exact_native_box']]
        before = full = F(1)
        for p, n in zip(effective, native):
            before *= p[1] - p[0]
            full *= n[1] - n[0]
        effective_volume += before
        original_volume += full
        if identity in closed:
            ranks.append(dict(id=identity, retained_fraction=0.0, excluded=True))
            continue
        bound = final[identity]
        assert len(bound) == 18
        volume = F(1)
        coordinates = []
        for j, (p, c, request) in enumerate(zip(effective, bound, cell['request_box'])):
            assert request[0] <= c[0] <= c[1] <= request[1]
            lo, hi = max(p[0], F(c[0])), min(p[1], F(c[1]))
            assert lo <= hi
            if lo > p[0] or hi < p[1]:
                changed[j] += 1
                coordinates.append(j)
            volume *= hi - lo
        remaining += volume
        ranks.append(dict(id=identity, retained_fraction=float(volume/before), coordinates=coordinates))
    ranks.sort(key=lambda row: (row['retained_fraction'], row['id']))
    report = dict(status='HC4_DIAGNOSTIC_PENDING_LIVE_ARITHMETIC_REPLAY',
                  complete_requested_partition_preserved=True, requested_cells=len(initial),
                  visited_cells=len(seen), unprocessed_cells=len(initial)-len(seen),
                  excluded_cells=len(closed), retained_cells=len(final),
                  seconds=run['result']['seconds'],
                  changed_coordinate_cell_counts={NAMES[j]: count for j, count in sorted(changed.items())},
                  remaining_fraction_of_beam_clipped_requests=str(remaining/effective_volume),
                  remaining_fraction_float=float(remaining/effective_volume),
                  remaining_fraction_of_original_request_cells=str(remaining/original_volume),
                  remaining_original_fraction_float=float(remaining/original_volume),
                  strongest_contracted_cells=ranks[:20],
                  input_hashes={str(path):sha(path) for path in (args.run,args.requests,log)},
                  source_sha256=sha(Path(__file__)), actual_exclusions_promoted=False,
                  global_recovery_proved=False)
    args.output.write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps({key:value for key,value in report.items() if key not in (
        'remaining_fraction_of_beam_clipped_requests','remaining_fraction_of_original_request_cells',
        'input_hashes','strongest_contracted_cells')}), flush=True)


if __name__ == '__main__':
    main()
