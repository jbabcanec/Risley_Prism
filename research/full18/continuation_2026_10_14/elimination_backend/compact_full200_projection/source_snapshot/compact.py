"""Exact elimination of deterministic sample helpers before real elimination.

Only equations of the form a=f(previous variables) are substituted.  There
is no division, pivot condition, root choice, approximation, or rank test.
For every assignment of the retained variables the removed acyclic equations
have exactly one extension.  Substitution in *every* remaining guard and
observation consequently preserves the existential compatible set exactly.

In particular this never eliminates the shared giant-rotation coordinates,
their eight charts, the five positive optical roots, sampled tilt variables,
or intersection position variables.  Their defining equations are nonlinear
or require division, and are left to the exact real-algebraic backend.
"""
from __future__ import annotations

import copy
import re
import time

from compiler import CompiledProblem, z3


_HELPER_NAME = re.compile(
    r'k[0-9]+_p[123]_(?:D|Lprev2|dot_u_X|dot_u_p|P|Z|X|Y|L|'
    r'remaining_distance_numerator|ZP)\Z'
)


def eliminate_definitions(problem: CompiledProblem) -> CompiledProblem:
    """Return an equivalent smaller existential graph, charging rewrite time.

    A memoized DAG rewrite visits each original expression only once.  The
    dependency-cycle check makes the unique-extension premise executable.
    Original constraints, variables, and metadata are not mutated.
    """
    started = time.perf_counter()
    if not isinstance(problem, CompiledProblem):
        raise TypeError('Expected a CompiledProblem')
    if problem.metadata.get('definition_elimination'):
        raise ValueError('Helper-definition elimination already applied')
    helpers = {
        name for name in problem.metadata['variable_groups']['sample_auxiliary']
        if _HELPER_NAME.fullmatch(name)
    }
    definitions = {}
    defining_indices = set()
    for index, constraint in enumerate(problem.constraints):
        if not z3.is_eq(constraint):
            continue
        lhs, rhs = constraint.children()
        if not z3.is_const(lhs) or lhs.sort().kind() != z3.Z3_REAL_SORT:
            continue
        name = str(lhs)
        if name not in helpers:
            continue
        if lhs.get_id() in definitions:
            raise AssertionError('More than one explicit definition for ' + name)
        definitions[lhs.get_id()] = (name, rhs)
        defining_indices.add(index)
    eliminated_names = {name for name, _ in definitions.values()}
    if eliminated_names != helpers:
        raise AssertionError('Every selected helper must have exactly one explicit definition')
    if eliminated_names & set(problem.metadata['variable_groups']['shared_physical']):
        raise AssertionError('Cannot eliminate a physical coordinate')
    if eliminated_names & set(problem.metadata['variable_groups']['shared_rotor_lift']):
        raise AssertionError('Cannot eliminate a shared rotor lift')

    memo = {}
    active_definitions = set()
    resolved_definitions = set()

    def rewrite(expression):
        identity = expression.get_id()
        if identity in memo:
            return memo[identity]
        if identity in definitions:
            if identity in active_definitions:
                raise AssertionError('Cycle in sample helper definitions')
            active_definitions.add(identity)
            result = rewrite(definitions[identity][1])
            active_definitions.remove(identity)
            resolved_definitions.add(identity)
        else:
            children = expression.children()
            rewritten = [rewrite(child) for child in children]
            if all(a.get_id() == b.get_id() for a, b in zip(children, rewritten)):
                result = expression
            else:
                result = expression.decl()(*rewritten)
        memo[identity] = result
        return result

    # Resolve also a helper that occurs only in its own defining equation:
    # unique extension remains valid for these redundant unused auxiliaries.
    for identity, (name, _) in definitions.items():
        rewrite(problem.variables[name])
    if resolved_definitions != set(definitions):
        raise AssertionError('Not all definitions were resolved')
    constraints = []
    retained_index_map = {}
    for old_index, constraint in enumerate(problem.constraints):
        if old_index not in defining_indices:
            retained_index_map[old_index] = len(constraints)
            constraints.append(rewrite(constraint))
    variables = {name: variable for name, variable in problem.variables.items()
                 if name not in eliminated_names}
    outputs = {k: tuple(rewrite(v) for v in pair)
               for k, pair in problem.sample_outputs.items()}
    metadata = copy.deepcopy(problem.metadata)
    metadata['variable_groups']['sample_auxiliary'] = [
        name for name in metadata['variable_groups']['sample_auxiliary']
        if name not in eliminated_names
    ]
    metadata['sample_auxiliary_real_variables'] -= len(eliminated_names)
    metadata['real_variables'] -= len(eliminated_names)
    metadata['assertions'] = len(constraints)
    metadata['constraint_counts']['optical_and_traversal'] -= len(defining_indices)
    metadata['giant_bound_constraint_indices'] = [
        retained_index_map[i] for i in metadata['giant_bound_constraint_indices']
    ]
    metadata.pop('last_solver_ordering', None)
    metadata['definition_elimination'] = {
        'method': 'memoized simultaneous substitution of acyclic explicit sample definitions',
        'eliminated_real_variables': len(eliminated_names),
        'eliminated_equalities': len(defining_indices),
        'eliminated_names': sorted(eliminated_names),
        'input_real_variables': problem.metadata['real_variables'],
        'output_real_variables': metadata['real_variables'],
        'input_assertions': len(problem.constraints),
        'output_assertions': len(constraints),
        'original_dag_expressions_visited': len(memo),
        'acyclic_definitions_checked': True,
        'all_other_assertions_retained_and_substituted': True,
        'physical_and_rotor_shared_variables_unchanged': True,
        'positive_roots_tilts_intersection_variables_retained': True,
        'equivalence': 'For every retained assignment the eliminated equations have one extension; all other predicates are substituted identically.',
        'seconds': time.perf_counter()-started,
    }
    return CompiledProblem(constraints, variables, metadata, outputs)


compact_problem = eliminate_definitions
