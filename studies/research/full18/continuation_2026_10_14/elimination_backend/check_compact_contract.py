"""Independent exact audit of deterministic-definition elimination.

The checker resolves definitions with graphlib topological sorting and Z3's
substitute, independently of compact.py's recursive memoized rewriter. It
compares every retained assertion, output, and physical coordinate. This is
an equivalence audit, not a timing test or a completed compatible-set solve.
"""
from collections import Counter
from graphlib import TopologicalSorter
from pathlib import Path
import hashlib
import json
import re

import compiler as c
import compact
z3 = c.z3
HERE = Path(__file__).resolve().parent
RECORD = HERE.parents[1]/'continuation_2026_10_13/roundtrip_demo/scan_input.json'
ALLOWED_SUFFIXES = {'D', 'Lprev2', 'dot_u_X', 'dot_u_p', 'P', 'Z', 'X', 'Y',
                    'L', 'remaining_distance_numerator', 'ZP'}


def independently_resolve(problem):
    selected = {}
    for name in problem.metadata['variable_groups']['sample_auxiliary']:
        match = re.fullmatch(r'k(\d+)_p([123])_(.+)', name)
        if match and match.group(3) in ALLOWED_SUFFIXES:
            selected[name] = problem.variables[name]
    definitions, indices = {}, set()
    for index, assertion in enumerate(problem.constraints):
        if not z3.is_eq(assertion):
            continue
        lhs, rhs = assertion.children()
        if z3.is_const(lhs) and str(lhs) in selected:
            name = str(lhs)
            assert lhs.eq(selected[name])
            assert name not in definitions, 'Definition is not unique'
            definitions[name] = rhs
            indices.add(index)
    assert set(definitions) == set(selected)
    cache = {}

    def helper_dependencies(expression):
        identity = expression.get_id()
        if identity not in cache:
            if z3.is_const(expression) and str(expression) in selected:
                result = frozenset([str(expression)])
            else:
                result = frozenset().union(*(helper_dependencies(child)
                                             for child in expression.children()))
            cache[identity] = result
        return cache[identity]

    graph = {name: helper_dependencies(rhs) for name, rhs in definitions.items()}
    order = tuple(TopologicalSorter(graph).static_order())  # rejects every cycle
    assert set(order) == set(selected)
    resolved = {}
    for name in order:
        replacements = [(selected[dep], resolved[dep]) for dep in sorted(graph[name])]
        resolved[name] = (z3.substitute(definitions[name], *replacements)
                          if replacements else definitions[name])
        assert not helper_dependencies(resolved[name])

    def independent_substitute(expression):
        replacements = [(selected[name], resolved[name])
                        for name in sorted(helper_dependencies(expression))]
        return z3.substitute(expression, *replacements) if replacements else expression

    return selected, indices, independent_substitute


def ordering_contract(problem):
    original_ids = Counter(row.get_id() for row in problem.constraints)
    for strategy in ('default', 'giant_first'):
        ordered = problem.ordered_constraints(strategy)
        assert Counter(row.get_id() for row in ordered) == original_ids
        if strategy == 'giant_first':
            expected = [problem.constraints[i] for i in
                        problem.metadata['giant_bound_constraint_indices']]
            assert len(expected) == (6 if problem.metadata['variant'] == 'lifted' else 0)
            assert all(a.eq(b) for a, b in zip(ordered[:len(expected)], expected))
    return True


def audit_variant(record, variant):
    original = c.build_problem(record, variant)
    before_metadata = json.dumps(original.metadata, sort_keys=True)
    before_ids = tuple(row.get_id() for row in original.constraints)
    before_names = tuple(original.variables)
    reduced = compact.eliminate_definitions(original)
    # The input graph remains available as the exact unreduced fallback.
    assert json.dumps(original.metadata, sort_keys=True) == before_metadata
    assert tuple(row.get_id() for row in original.constraints) == before_ids
    assert tuple(original.variables) == before_names
    selected, removed_indices, substitute = independently_resolve(original)
    assert len(selected) == len(removed_indices) == 33*record.sample_count
    report = reduced.metadata['definition_elimination']
    assert set(report['eliminated_names']) == set(selected)
    assert set(reduced.variables) == set(original.variables)-set(selected)

    preserved = 0
    for index, assertion in enumerate(original.constraints):
        if index in removed_indices:
            # This removed equation, with coefficient one on its own helper,
            # becomes an identity under the independent unique extension.
            lhs, rhs = assertion.children()
            assert substitute(lhs).eq(substitute(rhs))
            continue
        expected = substitute(assertion)
        assert reduced.constraints[preserved].eq(expected), f'Changed assertion {index}'
        preserved += 1
    assert preserved == len(reduced.constraints)
    for sample, outputs in original.sample_outputs.items():
        assert all(substitute(a).eq(b) for a, b in
                   zip(outputs, reduced.sample_outputs[sample]))
    for group in ('shared_physical', 'shared_rotor_lift', 'chart_bool'):
        assert original.metadata['variable_groups'][group] == reduced.metadata['variable_groups'][group]
        for name in original.metadata['variable_groups'][group]:
            assert original.variables[name].eq(reduced.variables[name])
    assert original.query_constraints() == reduced.query_constraints() == []
    for name in ('record_sha256', 'epsilon_exact', 'selected_samples', 'complete_record',
                 'native_prior', 'algebraic_endpoints', 'chart_combinations_retained'):
        assert original.metadata[name] == reduced.metadata[name]
    for group in ('prior', 'shared_rotor', 'sample_rotor', 'observation'):
        assert original.metadata['constraint_counts'][group] == reduced.metadata['constraint_counts'][group]
    assert original.metadata['constraint_counts']['optical_and_traversal'] - len(selected) == reduced.metadata['constraint_counts']['optical_and_traversal']
    for name in original.variables:
        if re.fullmatch(r'k\d+_p[123]_(?:H|E|ux|uy|exit_x|exit_y|next_x|next_y)', name):
            assert name in reduced.variables
    assert ordering_contract(original) and ordering_contract(reduced)
    return {'variant': variant, 'samples': record.sample_count,
            'acyclic_unique_definitions_independently_checked': len(selected),
            'removed_definitions_become_exact_identities': len(removed_indices),
            'all_other_assertions_independently_substituted_and_compared': preserved,
            'observation_inequalities_preserved': reduced.metadata['constraint_counts']['observation'],
            'all_physical_prior_and_branch_predicates_preserved': True,
            'positive_roots_tilts_intersection_variables_retained': True,
            'input_graph_unmodified': True,
            'default_and_giant_first_constraint_multisets_equal': True,
            'original_real_variables': original.metadata['real_variables'],
            'compacted_real_variables': reduced.metadata['real_variables'],
            'original_assertions': len(original.constraints),
            'compacted_assertions': len(reduced.constraints),
            'record_sha256': record.input_sha256,
            'epsilon_exact': str(record.epsilon)}


def main():
    record = c.load_record(RECORD)
    assert record.sample_count == 200
    rows = [audit_variant(record, variant) for variant in ('direct', 'lifted')]
    result = {'status': 'PASS', 'variants': rows,
              'scope': 'exact acyclic-definition elimination and full-record contract audit',
              'logical_equivalence': 'Every retained assignment has exactly one extension to the removed helpers; every other original predicate is retained under that substitution.',
              'full_compatible_set_computed': False,
              'runtime_speedup_established': False,
              'hidden_truth_or_local_parameter_box_read': False,
              'source_sha256': {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                for p in (Path(__file__), Path(c.__file__), Path(compact.__file__))}}
    (HERE/'compact_contract_checks.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
