"""Replay every integer event from certified, inherited amplitude intervals.

The parent is a completed partial global cover, not a heuristic seed. Every
unvisited parent label survives. No floating point C++ predicate is trusted.
"""
from pathlib import Path
import argparse, json, os, sys, time
from fractions import Fraction as F
for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[name] = '1'
HERE = Path(__file__).resolve().parent
BASE = HERE.parent
ROOT = BASE.parents[1]
sys.path[:0] = [str(ROOT), str(BASE/'ibex'), str(HERE)]
import risley_lattice.validated_arithmetic
import current_phase16_context as parent_gate
import first_speed_refinement as phase16
import directed_signed_output_magnitude_v7 as optical_gate
OPTICAL_SHA = '1342684ca86101248b93b7653716af8b988f4d07d216b64ddddf650867a772c1'
import verify_signed_amplitude_v6 as core
import numpy as np


def replay(labels, trace, final, table, rows, limit, processed, uppers, lowers, row_offset):
    code = labels['key']*np.uint64(4096)+labels['phase']
    trace_code = trace['key']*np.uint64(4096)+trace['phase']
    if np.any(code[1:] <= code[:-1]):
        raise ValueError('Parent labels not sorted and distinct')
    if (np.any(trace['key'] >= 128*core.M**3) or
            np.any(trace['phase'] >= 4096) or np.any(trace['kind'] > 3)):
        raise ValueError('Trace label/kind outside domain')
    ids = np.searchsorted(code, trace_code)
    if np.any(ids >= len(code)) or np.any(code[ids] != trace_code):
        raise ValueError('Trace names an absent parent label')
    if np.any(trace['step'] >= processed) or np.any(trace['step'][1:] < trace['step'][:-1]):
        raise ValueError('Trace step prefix/order invalid')
    S = int(table[1600, 1])
    bounds = np.stack([np.stack([labels['a'+str(j)], labels['b'+str(j)]], axis=1)
                       for j in range(3)], axis=1).copy()
    if np.any(bounds < 0) or np.any(bounds > S) or np.any(bounds[:, :, 0] > bounds[:, :, 1]):
        raise ValueError('Invalid inherited necessary amplitude bounds')
    alive = np.ones(len(labels), dtype=bool)
    updates = np.zeros(processed, dtype=np.int64)
    removed = np.zeros(processed, dtype=np.int64)
    smallest = None
    breaks = (np.r_[0, np.flatnonzero(trace['step'][1:] != trace['step'][:-1])+1, len(trace)]
              if len(trace) else np.array([0]))
    for begin, end in zip(breaks[:-1], breaks[1:]):
        step = int(trace[begin]['step'])
        used, inverse = np.unique(ids[begin:end], return_inverse=True)
        values = phase16.coefficients(table, rows[(step % limit+row_offset) % len(rows)], labels['key'][used],
                                   labels['phase'][used], uppers, lowers)
        rhs = int(rows[(step % limit+row_offset) % len(rows), 4])*core.Q
        for offset, t in enumerate(trace[begin:end]):
            idx = int(ids[begin+offset])
            if not alive[idx]:
                raise ValueError('Trace updates an already excluded label')
            gap = core.apply_event(bounds[idx], values[inverse[offset]], rhs,
                                   int(t['kind']), int(t['lo']), int(t['hi']))
            if gap is None:
                updates[step] += 1
            else:
                alive[idx] = False
                removed[step] += 1
                smallest = gap if smallest is None else min(smallest, gap)
    keep = np.flatnonzero(alive)
    if (len(final) != len(keep) or not np.array_equal(final['key'], labels['key'][keep]) or
            not np.array_equal(final['phase'], labels['phase'][keep])):
        raise ValueError('Removed/retained parent partition gap')
    for j in range(3):
        if (not np.array_equal(final['a'+str(j)], bounds[keep, j, 0]) or
                not np.array_equal(final['b'+str(j)], bounds[keep, j, 1])):
            raise ValueError('Retained amplitude bound differs from exact inherited trace')
    return keep, updates, removed, smallest


def run(summary_path):
    started = time.perf_counter()
    summary_path = Path(summary_path).resolve()
    summary = json.loads(summary_path.read_text())
    r = summary['result']
    context = parent_gate.context()
    parent = context['receipt']
    if (summary['parent_independent_receipt_sha256'] != parent_gate.SCAN_SHA or
            summary['original_amplitude_constraints_inherited'] is not True or
            r['inherited_necessary_amplitude_bounds'] is not True):
        raise ValueError('Unknown inherited amplitude proof scope')
    runner = BASE/'ibex/run_signed_amplitude_first_speed.py'
    source = BASE/'ibex/signed_amplitude_first_speed.cpp'
    if (core.sha(runner) != summary['runner_source_sha256'] or
            core.sha(source) != summary['build']['source_sha256']):
        raise ValueError('Changed inherited scan source')
    optical_path = core.path(summary['optical_certificate_path'])
    if core.sha(optical_path) != OPTICAL_SHA:
        raise ValueError('Unknown optical theorem')
    optical = json.loads(optical_path.read_text())
    if not optical_gate.verify(context['record'], optical):
        raise ValueError('Completed first-lower optical composition failed')
    _, optical_context = optical_gate.current_key(context['record'])
    for name, h in optical_context['closure'].items():
        if name in context['bindings'] and context['bindings'][name] != h:
            raise ValueError('Conflicting optical continuation closure')
        context['bindings'][name] = h
    table_path = BASE/'algebra/directed_magnitude_tables_32000/sin32000_i64le.bin'
    row_path = BASE/'algebra/directed_magnitude_tables/rows_i64le.bin'
    expanded_path = BASE/'ibex/global_magnitude/first_speed_phase16_inherited.bin'
    manifest_path = expanded_path.with_suffix('.json')
    manifest = json.loads(manifest_path.read_text())
    if (manifest['parent_receipt_sha256'] != parent_gate.SCAN_SHA or
            manifest['parent_state_sha256'] != core.sha(context['state_path']) or
            manifest['source_sha256'] != core.sha(Path(phase16.__file__)) or
            manifest['output_sha256'] != core.sha(expanded_path) or
            manifest['full_closed_parent_union_preserved'] is not True or
            summary['full_closed_first_speed_parent_partition_expanded'] is not True):
        raise ValueError('Changed phase subdivision scope')
    expanded = phase16.expand(context['states'])
    if expanded.tobytes() != expanded_path.read_bytes() or len(expanded) != 2*len(context['states']):
        raise ValueError('Closed child partition differs from exact parent bisection')
    required = (expanded_path, parent_gate.SCAN, optical_path, table_path, row_path, manifest_path)
    if {core.path(n).resolve() for n in summary['input_hashes']} != {p.resolve() for p in required}:
        raise ValueError('Unexpected inherited scan inputs')
    core.hashes(summary['input_hashes'])
    core.hashes(summary['output_hashes'])
    table, table_bindings = phase16.table_context(context['record'])
    for name, h in table_bindings.items():
        if name in context['bindings'] and context['bindings'][name] != h:
            raise ValueError('Conflicting refined sine table dependency')
        context['bindings'][name] = h
    rows = np.fromfile(row_path, dtype='<i8').reshape(-1, 5)
    uppers = tuple(int(F(v)) for v in optical['partial_caps'])
    lowers = tuple(int(F(v)) for v in optical['partial_lowers'])
    if uppers != (512,384,256) or lowers != (1,10,10):
        raise ValueError('Changed completed first-lower bounds')
    if (tuple(r['upper_caps']) != uppers or tuple(r['lower_caps']) != lowers or
            r['integer_scale'] != core.Q or r['initial_amplitude_global_envelope'] != [0, int(table[1600, 1])]):
        raise ValueError('Wrong runtime theorem/scale/envelope')
    row_offset = r['row_offset']
    if type(row_offset) is not int or not 0<=row_offset<len(rows):
        raise ValueError('Invalid cyclic observation row offset')
    limit, passes, processed = r['rows_per_pass'], r['requested_passes'], r['processed_steps']
    if (any(type(x) is not int for x in (limit, passes, processed)) or
            not 0 <= limit <= len(rows) or not 1 <= passes <= 8 or
            not 0 <= processed <= passes*limit or r['total_rows'] != len(rows)):
        raise ValueError('Invalid bounded step prefix')
    prefix = summary_path.with_suffix('')
    trace_path, state_path, progress_path = [Path(str(prefix)+s)
        for s in ('.trace.bin', '.remaining.bin', '.progress.jsonl')]
    if {core.path(n).resolve() for n in summary['output_hashes']} != {p.resolve() for p in (trace_path, state_path, progress_path)}:
        raise ValueError('Unexpected resumed scan outputs')
    if trace_path.stat().st_size % 36 or state_path.stat().st_size % 60:
        raise ValueError('Truncated resumed scan wire record')
    labels = expanded
    trace = np.fromfile(trace_path, dtype=core.TRACE_DTYPE)
    final = np.fromfile(state_path, dtype=core.STATE_DTYPE)
    keep, updates, removed, smallest = replay(labels, trace, final, table, rows,
                                             limit, processed, uppers, lowers, row_offset)
    progress = [json.loads(line) for line in progress_path.read_text().splitlines()]
    if len(progress) != processed:
        raise ValueError('Progress prefix incomplete')
    left = len(labels)
    for step, p in enumerate(progress):
        left -= int(removed[step])
        if p != dict(step=step, row=(step % limit+row_offset) % len(rows), updates=int(updates[step]),
                     removed=int(removed[step]), remaining=left):
            raise ValueError('Progress counters differ from exact events')
    counts = dict(input_phase_cells=len(labels), removed_phase_cells=int(removed.sum()),
                  remaining_phase_cells=len(keep), remaining_native_cells=len(np.unique(final['key'])),
                  bound_updates=int(updates.sum()))
    for key, value in counts.items():
        if type(r[key]) is not int or r[key] != value:
            raise ValueError('Resumed counter differs: '+key)
    # Recheck the complete predecessor closure and every file after arithmetic.
    parent_gate.completed.check(context['bindings'])
    core.hashes(summary['input_hashes'])
    core.hashes(summary['output_hashes'])
    if (core.sha(runner) != summary['runner_source_sha256'] or
            core.sha(source) != summary['build']['source_sha256']):
        raise ValueError('Producer changed during replay')
    total = 2*parent['total_original_labelled_phase_grid_cells']
    combined = 2*parent['combined_excluded_labelled_phase_grid_cells']+counts['removed_phase_cells']
    if combined+len(keep) != total:
        raise ValueError('Original global cover conservation failed')
    sources = {str(p.relative_to(ROOT)): core.sha(p) for p in (
        Path(__file__), Path(core.__file__), Path(core.phase.__file__),
        Path(core.phase.prior.__file__), Path(parent_gate.__file__), Path(optical_gate.__file__), Path(phase16.__file__), runner, source)}
    return dict(schema='independently_replayed_inherited_signed_amplitude_first_speed.v1',
        status='CERTIFIED_PARTIAL_GLOBAL_EXCLUSION', record_sha256=parent['record_sha256'],
        predecessor_independent_certificate_sha256=parent_gate.SCAN_SHA,
        scan_summary_sha256=core.sha(summary_path), scan_input_hashes=summary['input_hashes'],
        scan_output_hashes=summary['output_hashes'], source_hashes=sources,
        predecessor_dependency_hashes=context['bindings'],
        optical_certificate_sha256=OPTICAL_SHA, partial_caps=uppers, partial_lowers=lowers,
        counts=counts, processed_steps=processed, rows_per_pass=limit, row_offset=row_offset,
        exact_integer_contractions_replayed=counts['bound_updates'],
        strict_empty_labels_replayed=counts['removed_phase_cells'], minimum_strict_integer_support_gap=smallest,
        inherited_necessary_amplitude_intervals_preserved=True,
        phase_bins_per_prism=16,exact_closed_children_per_parent=2,
        refined_speed_axis=0,native_speed_widths=('1/800','1/400','1/400'),
        native_key_encoding='parent_depth2_native_key*2+first_speed_child_bit',
        exact_parent_subdivision_freshly_reconstructed=True,
        remaining_amplitude_bounds_are_necessary_outer_bounds=True,
        complete_removed_retained_parent_partition=True,
        total_original_labelled_phase_grid_cells=total, combined_excluded_labelled_phase_grid_cells=combined,
        remaining_labelled_phase_grid_cells=len(keep), remaining_native_grid_cells=counts['remaining_native_cells'],
        original_prior_excluded_volume_fraction=str(F(combined, total)),
        contracted_amplitude_volume_not_counted=True,
        full_original_native_prior_preserved_by_necessary_contractions=True,
        all18_unknown_native_parameters=True, physical_order_preserved=True,
        cpp_predicates_or_counts_trusted=False, remaining_cells_are_not_compatibility_witnesses=True,
        global_recovery_proved=False, seconds=time.perf_counter()-started)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('summary', type=Path)
    ap.add_argument('--output', type=Path, required=True)
    args = ap.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    report = run(args.summary)
    args.output.write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps({k: report[k] for k in ('status', 'counts', 'minimum_strict_integer_support_gap', 'seconds')}), flush=True)
