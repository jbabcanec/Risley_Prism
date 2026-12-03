"""Exact exporter parity and compilation-cost controls on the one frozen record."""
import os
for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[name] = '1'
from pathlib import Path
from fractions import Fraction as F
from unittest.mock import patch
import argparse
import hashlib
import json
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from risley_lattice import exact_smt_graph as original
from risley_lattice import recoverability_graph as adapter
from risley_lattice import recoverability_query as query
from risley_lattice import exact_real_backend as backend


def _reject(call):
    try:
        call()
    except ValueError:
        return
    raise AssertionError('Changed frozen helper was accepted')


def checks():
    started = time.monotonic()
    record_path = ROOT/'experiments/global_recovery_2026_11_01/discovery/record.json'
    record = json.loads(record_path.read_text())
    y = tuple(tuple(F.from_float(v) for v in row) for row in record['positions'])
    eta = F.from_float(record['eta'])
    prefix_checks = []
    full_checks = []
    with patch.object(backend, 'solve_smt2', side_effect=AssertionError('No optical solve in adapter checks')):
        for indices, prefix in (((0,), 'feasible_'), ((1, 19), 'left_'), ((0, 199), 'right_')):
            observations = {k: y[k] for k in indices}
            previous = original.export_graph(indices, prefix=prefix, observations=observations, eta=eta)
            current = adapter.export_graph(indices, prefix=prefix, observations=observations, eta=eta)
            for key, value in previous.items():
                if key != 'body_with_local_definitions':
                    assert current[key] == value, (indices, key)
            assert isinstance(previous['body_with_local_definitions'], str)
            assert current['body_with_local_definitions'] is None
            assert current['construction_metadata']['quantified_body_constructed'] is False
            assert current['construction_metadata']['mathematical_constraints_changed'] is False
            prefix_checks.append(dict(indices=list(indices), prefix=prefix,
                all_emitted_parts_and_original_metadata_equal=True,
                smtlib_sha256=hashlib.sha256(current['smt2'].encode()).hexdigest()))

        # Every full200 emitted formula must remain byte-for-byte equal to
        # the previously saved canonical UTF-8 query hash. The old .smt2
        # writer used platform line endings, so read_text normalizes those
        # serialization-only CRLFs before the additional text comparison.
        directory = ROOT/'experiments/recoverability_2026_11_02/frozen_full_record'
        for stage in ('ambiguity_outer', 'ambiguity_inner', 'ambiguity_exact', 'feasibility'):
            timer = time.monotonic()
            if stage == 'feasibility':
                current = query.build_feasibility_query(y, eta=eta)
            else:
                current = query.build_ambiguity_query(y, eta=eta, separator=stage.split('_')[1])
            seconds = time.monotonic()-timer
            old = json.loads((directory/(stage+'.query.json')).read_text())
            assert current['query_sha256'] == old['query_sha256']
            assert current['input_sha256'] == old['input_sha256']
            assert current['model_names'] == old['model_names']
            assert current['physical_mappings'] == old['physical_mappings']
            assert current['smt2'] == (directory/(stage+'.smt2')).read_text()
            full_checks.append(dict(stage=stage, sample_count=len(y), compilation_seconds=seconds,
                smtlib_bytes=len(current['smt2'].encode()), query_sha256=current['query_sha256'],
                byte_identical_to_preoptimization_emission=True,
                input_binding_identical=True))

        # No cache is necessary after removing the unused quadratic string
        # construction. Returned mutable lists can never corrupt a later call.
        options = dict(prefix='control_', observations={0: y[0]}, eta=eta)
        first = adapter.export_graph((0,), **options)
        declaration = first['declarations'][0]
        first['declarations'][0] = '(corrupted caller-owned value)'
        assert adapter.export_graph((0,), **options)['declarations'][0] == declaration
        corrupted = dict(adapter.HELPER_PINS)
        corrupted['risley_lattice/exact_smt_graph.py'] = '0'*64
        with patch.object(adapter, 'HELPER_PINS', corrupted):
            _reject(lambda: adapter.export_graph((0,), **options))
        with patch.object(original, '__file__', str(ROOT/'other.py')):
            _reject(lambda: adapter.export_graph((0,), **options))

    snapshot = ROOT/'experiments/recoverability_2026_11_02/source_snapshots/recoverability_query_v1.py'
    assert hashlib.sha256(snapshot.read_bytes()).hexdigest() == 'c1170f90729e4a4d981e16111cc54ac82309d4f03da50f8d4216606497887090'
    return dict(status='PASS', selected_index_parity=prefix_checks, full_record_query_parity=full_checks,
        no_cache=True, caller_mutation_isolated=True, changed_frozen_helper_rejected=True,
        only_unused_quantified_body_omitted=True, mathematical_constraints_changed=False,
        solver_invocations=0, candidate_or_truth_read=False,
        record_sha256=hashlib.sha256(record_path.read_bytes()).hexdigest(),
        adapter_source_sha256=hashlib.sha256(Path(adapter.__file__).read_bytes()).hexdigest(),
        query_source_sha256=hashlib.sha256(Path(query.__file__).read_bytes()).hexdigest(),
        frozen_helper_hashes=adapter.HELPER_PINS,
        test_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        seconds=time.monotonic()-started)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--output', type=Path)
    args = parser.parse_args(); result = checks(); text = json.dumps(result, indent=2)+'\n'
    if args.output:
        with args.output.open('x', encoding='utf-8') as stream:
            stream.write(text)
    print(text)
