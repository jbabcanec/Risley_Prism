"""Independent exact proof controls for the recurrence optical graph."""
import os
for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[name] = '1'
from pathlib import Path
from fractions import Fraction as F
from unittest.mock import patch
import argparse
import hashlib
import json
import re
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from risley_lattice import recoverability_recurrence as recurrence
from risley_lattice import recoverability_graph as previous
from risley_lattice import exact_real_backend as backend


def _hash(value):
    return hashlib.sha256(json.dumps(value, separators=(',', ':')).encode()).hexdigest()


def _optical_assertions(graph, aliases):
    """Compare unchanged optics modulo ONLY the proved norm/root substitutions.

    Structural hashes expand named definitions without polynomial expansion.
    The old 1+U^2+W^2 nodes and new 1+a^2 nodes receive the same norm token.
    Old duplicated positive root symbols use the new unique-root representative.
    All other polynomial grouping, signs, constants and guards must match.
    """
    metadata = graph['metadata']; prefix = metadata['instance_prefix']
    definitions = {row['name']: row for row in metadata['definitions']}
    norm = {}
    rotor = re.compile(re.escape(prefix)+r'([uw])_([123])_([0-9]+)$')
    def square(name):
        row = definitions.get(name)
        if row and row['op'] == '*' and len(row['children']) == 2 and row['children'][0] == row['children'][1]:
            return row['children'][0]
        return None
    for name, row in definitions.items():
        children = row['children']
        if row['op'] != '+' or children[0] != '1':
            continue
        if len(children) == 2:
            child = square(children[1])
            if child in [prefix+'a'+str(j) for j in (1, 2, 3)]:
                norm[name] = child[-1]
        elif len(children) == 3:
            matches = [rotor.fullmatch(square(v) or '') for v in children[1:]]
            if (all(matches) and {m[1] for m in matches} == {'u', 'w'}
                    and (matches[0][2], matches[0][3]) == (matches[1][2], matches[1][3])):
                norm[name] = matches[0][2]
    cache = {}
    def canonical(name):
        if name in cache:
            return cache[name]
        if name in norm:
            value = _hash(('derived_radial_norm', norm[name]))
        elif name in definitions:
            row = definitions[name]
            value = _hash((row['op'], [canonical(v) for v in row['children']]))
        else:
            value = _hash(('leaf', aliases.get(name, name)))
        cache[name] = value
        return value
    suffixes = (':square', ':positive', ':forward', ':intersection', ':local_transfer',
                ':observation_lower', ':observation_upper')
    assertions = {_hash((c['relation'], canonical(c['left']), canonical(c['right'])))
                  for c in metadata['constraints'] if c['label'].endswith(suffixes)}
    return assertions, len(norm)


def _complex_product(a, b):
    return a[0]*b[0]-a[1]*b[1], a[0]*b[1]+a[1]*b[0]


def _power(z, k):
    answer = (F(1), F(0))
    while k:
        if k & 1:
            answer = _complex_product(answer, z)
        z = _complex_product(z, z); k //= 2
    return answer


def _rational_rotor_controls():
    count = 0
    # Algebraic identity controls, not optical records or recovery attempts.
    for h, p, a in ((F(0), F(0), F(0)), (F(1, 4), F(-1, 10), F(2, 7)),
                    (F(-1, 3), F(1, 10), F(-2, 7))):
        q, qp = 1+h*h, 1+p*p
        c, s = (1-h*h)/q, 2*h/q
        u, w = a*(1-p*p)/qp, 2*a*p/qp
        assert c*c+s*s == 1 and q > 0 and qp > 0
        for k in range(200):
            assert u*u+w*w == a*a
            if k in (0, 1, 199):
                real, imaginary = _complex_product(_power((F(1), p), 2), _power((F(1), h), 2*k))
                denominator = qp*q**k
                assert u == a*real/denominator and w == a*imaginary/denominator
                count += 1
            u, w = c*u-s*w, s*u+c*w
    return dict(exact_high_index_comparisons=count, exact_norm_checks=600,
                indices=[0, 1, 199], floating_trigonometry_used=False)


def _local_lemmas():
    lemmas = [
        ('positive_denominator', ['h'], ['(not (> (+ 1 (* h h)) 0))']),
        ('shared_rotation_has_unit_norm', ['h', 'c', 's'], [
            '(= (* (+ 1 (* h h)) c) (- 1 (* h h)))',
            '(= (* (+ 1 (* h h)) s) (* 2 h))',
            '(not (= (+ (* c c) (* s s)) 1))']),
        ('anchor_has_wedge_norm', ['p', 'a', 'u', 'w'], [
            '(= (* (+ 1 (* p p)) u) (* a (- 1 (* p p))))',
            '(= (* (+ 1 (* p p)) w) (* 2 a p))',
            '(not (= (+ (* u u) (* w w)) (* a a)))']),
        ('step_preserves_norm', ['c', 's', 'a', 'u', 'w', 'v', 'z'], [
            '(= (+ (* c c) (* s s)) 1)', '(= (+ (* u u) (* w w)) (* a a))',
            '(= v (- (* c u) (* s w)))', '(= z (+ (* s u) (* c w)))',
            '(not (= (+ (* v v) (* z z)) (* a a)))']),
        ('positive_root_is_unique', ['x', 'z', 'r'], [
            '(= (* x x) r)', '(= (* z z) r)', '(> x 0)', '(> z 0)', '(not (= x z))']),
        ('shared_rotation_extension_is_unique', ['h', 'c', 's', 'v', 'w'], [
            '(= (* (+ 1 (* h h)) c) (- 1 (* h h)))',
            '(= (* (+ 1 (* h h)) s) (* 2 h))',
            '(= (* (+ 1 (* h h)) v) (- 1 (* h h)))',
            '(= (* (+ 1 (* h h)) w) (* 2 h))',
            '(or (not (= c v)) (not (= s w)))'])]
    result = []
    for name, symbols, assertions in lemmas:
        text = '\n'.join(['(set-logic QF_NRA)']+
            [f'(declare-fun {v} () Real)' for v in symbols]+[f'(assert {v})' for v in assertions])+'\n'
        checked = backend.solve_smt2(text, logic='QF_NRA', timeout_ms=3000, memory_mb=256, hard_wall_seconds=5)
        assert checked['status'] == 'unsat', (name, checked)
        result.append(dict(lemma=name, expected='unsat', status=checked['status'],
                           query_sha256=hashlib.sha256(text.encode()).hexdigest()))
    return result


def checks():
    started = time.monotonic()
    proof = recurrence.identities()
    assert len(proof['exact_zero_remainders']) == 11
    assert all(not p for p in proof['exact_zero_remainders'].values())
    rational = _rational_rotor_controls()
    lemmas = _local_lemmas()
    path = ROOT/'experiments/global_recovery_2026_11_01/discovery/record.json'
    record = json.loads(path.read_text())
    y = {k: tuple(F.from_float(v) for v in row) for k, row in enumerate(record['positions'])}
    eta = F.from_float(record['eta'])
    groups = []
    with patch.object(backend, 'solve_smt2', side_effect=AssertionError('No optical case solves')):
        for indices in ((0,), (0, 1), (199,), (0, 1, 199), (199, 1), tuple(range(200))):
            observed = {k: y[k] for k in indices}
            old = previous.export_graph(indices, prefix='audit_', observations=observed, eta=eta)
            new = recurrence.export_graph(indices, prefix='audit_', observations=observed, eta=eta)
            om, nm = old['metadata'], new['metadata']; contract = nm['recurrence_contract']
            assert om['coordinate_prior'] == nm['coordinate_prior']
            assert old['physical_variables'] == new['physical_variables']
            assert nm['statistics']['physical_unknowns'] == 18
            assert nm['sample_indices'] == list(indices)
            assert contract['rotor_state_indices'] == list(range(max(indices)+1))
            assert contract['optical_constraints_only_at_observed_samples']
            assert contract['exact_rotation_norm_derived_not_reasserted']
            assert len(new['auxiliary_variables']) == sum(nm['statistics']['declaration_roles'][k]
                for k in ('shared_rotation_constant', 'sample_rotor_coordinate', 'positive_optical_root', 'sample_local_position'))
            assert set(new['shared_variables']) == set(old['shared_variables'])
            assert nm['statistics']['declaration_roles']['shared_rotation_constant'] == 6
            assert nm['statistics']['declaration_roles']['sample_rotor_coordinate'] == 6*(max(indices)+1)
            assert nm['statistics']['declaration_roles']['sample_local_position'] == 6*len(indices)
            assert [row['index'] for row in nm['records']] == list(indices)
            for old_record, new_record in zip(om['records'], nm['records']):
                assert old_record['outputs'] == new_record['outputs']
                assert old_record['rotor_coordinates'] == new_record['rotor_coordinates']
                for oa, na in zip(old_record['axes'], new_record['axes']):
                    assert oa['observation_expression'] == na['observation_expression']
                    assert oa['output_symbol'] == na['output_symbol']
                    assert oa['local_positions'] == na['local_positions']
            aliases = {row['requested_name']: row['shared_root'] for row in contract['positive_root_reuses']}
            old_assertions, old_norms = _optical_assertions(old, aliases)
            new_assertions, new_norms = _optical_assertions(new, {})
            assert old_assertions == new_assertions
            assert new_norms == 3
            assert not any('norm' in c['label'] for c in nm['constraints'])
            assert contract['positive_root_reuse_count'] == 2*(len(indices)-1)
            if len(indices) == 200:
                full_old, full_new = om['statistics'], nm['statistics']
                assert full_new['named_polynomial_definitions'] < full_old['named_polynomial_definitions']
                assert full_new['max_assertion_degree_after_define_fun_inlining'] == 20
                assert full_new['declaration_roles']['positive_optical_root'] == 3202
            groups.append(dict(indices=list(indices), original_prior_identical=True,
                observed_optical_assertions_equal_after_only_proved_substitutions=True,
                distinct_physical_guard_and_observation_constraints=len(new_assertions),
                old_radial_nodes=old_norms, new_radial_nodes=new_norms,
                duplicate_positive_roots_removed=len(aliases),
                no_unobserved_optical_constraints=True))
        # Fresh outputs isolate caller mutation; no hidden memoized model state.
        a = recurrence.export_graph((0,), prefix='test_', observations={0: y[0]}, eta=eta)
        saved = a['declarations'][0]; a['declarations'][0] = 'changed'
        assert recurrence.export_graph((0,), prefix='test_', observations={0: y[0]}, eta=eta)['declarations'][0] == saved
    return dict(status='PASS', polynomial_identity_count=11, local_exact_unsat_lemmas=lemmas,
        exact_rational_rotor_controls=rational, graph_contract_checks=groups,
        original_full200_statistics=full_old, recurrent_full200_statistics=full_new,
        original_priors_and_all_observation_constraints_preserved=True,
        extra_unobserved_optical_conditions=False, no_case_search=True,
        adapter_not_wired_to_query_default=True,
        record_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        source_sha256=hashlib.sha256(Path(recurrence.__file__).read_bytes()).hexdigest(),
        test_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        seconds=time.monotonic()-started)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--output', type=Path)
    args = parser.parse_args(); result = checks(); text = json.dumps(result, indent=2)+'\n'
    if args.output:
        with args.output.open('x', encoding='utf-8') as stream:
            stream.write(text)
    print(text)
