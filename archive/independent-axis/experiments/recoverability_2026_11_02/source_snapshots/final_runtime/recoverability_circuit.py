"""Exact, bounded substitution of acyclic real polynomial circuit helpers.

This is a standalone compiler pass, not a solver or a domain restriction. It
keeps all original declared variables and assertions. At an occurrence of an
earlier Real definition, it substitutes that definition only if the entire
resulting expression remains within the requested degree and syntax-node
budgets. Named helpers that remain are degree-one indeterminates for this
*local* degree accounting; this is not the degree after full elimination.

Definitions are kept available while every use is rewritten, then only unused
Real definitions are deleted. This avoids a global substitution decision that
could explode a later consumer. Boolean and non-polynomial definitions remain.

Proof of equivalence: in the original acyclic definition order, each helper is
uniquely determined by preceding symbols. Replacing an occurrence by its
defining expression therefore preserves its value for every assignment. The
induction applies also to definitions already rewritten this way. Finally an
unused definition imposes no restriction: its value has a unique extension.
Thus projecting either formula onto the original declared variables gives
exactly the same feasible set, and deleted helpers can be uniquely recovered.
No guard, strict inequality, prior cap, or assertion is dropped or relaxed.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction as Q
import hashlib
import importlib.util
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location('_circuit_exact_backend',
    Path(__file__).with_name('recoverability_backend.py'))
backend = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(backend)


def _sha(value):
    return hashlib.sha256(value).hexdigest()


def source_hashes():
    return {**backend.source_hashes(), str(Path(__file__).resolve().relative_to(ROOT)):
            _sha(Path(__file__).read_bytes())}


@dataclass(frozen=True)
class _Info:
    nodes: int
    degree: int
    polynomial: bool
    constant: object = None


def _info(node, constants):
    """Conservative syntactic degree, with retained symbols of degree one."""
    if isinstance(node, str):
        if node in ('true', 'false'):
            return _Info(1, 0, False, node == 'true')
        if backend.syntax.NUMERAL.fullmatch(node):
            return _Info(1, 0, True, Q(node))
        value = constants.get(backend.syntax._symbol(node))
        return _Info(1, 0 if value is not None else 1,
                     not isinstance(value, bool), value)
    op = node[0]
    if op == '!':
        body = _info(node[1], constants)
        # Annotation tokens count towards the finite representation budget.
        return _Info(body.nodes+3, body.degree, False, body.constant)
    values = [_info(child, constants) for child in node[1:]]
    nodes = 1+sum(value.nodes for value in values)
    polynomial = op in ('+', '-', '*', '/', '^', 'to_real') and all(v.polynomial for v in values)
    degree = max((v.degree for v in values), default=0)
    constant = None
    terms = [v.constant for v in values]
    if op == '*':
        degree = sum(v.degree for v in values)
    elif op == '^':
        exponent = terms[1]
        if not isinstance(exponent, Q) or exponent.denominator != 1 or exponent < 0:
            raise ValueError('Validated polynomial exponent was not constant')
        degree = values[0].degree*exponent.numerator
    elif op == '/':
        degree = values[0].degree
    if op in ('+', '-', '*', '/', '^', 'to_real') and all(v is not None for v in terms):
        if op == '+':
            constant = sum(terms, Q(0))
        elif op == '-':
            constant = -terms[0] if len(terms) == 1 else terms[0]-sum(terms[1:], Q(0))
        elif op == '*':
            constant = Q(1)
            for term in terms:
                constant = backend.syntax._bounded(constant*term)
        elif op == '/':
            constant = terms[0]/terms[1]
        elif op == '^':
            base, n = terms[0], terms[1].numerator
            if base not in (0, 1, -1) and n*max(base.numerator.bit_length(), base.denominator.bit_length()) > backend.syntax.MAX_CONSTANT_BITS:
                raise MemoryError('Constant power exceeds the exact arithmetic budget')
            constant = base**n
        else:
            constant = terms[0]
        constant = backend.syntax._bounded(constant)
    elif op == 'ite' and isinstance(terms[0], bool):
        constant = terms[1 if terms[0] else 2]
    return _Info(nodes, degree, polynomial, constant)


def _occurrences(node, candidates, path=()):
    """Original leaf occurrences only; inserted trees are not expanded again."""
    if isinstance(node, str):
        name = backend.syntax._symbol(node)
        if name in candidates:
            yield path, name
        return
    indices = (1,) if node[0] == '!' else range(1, len(node))
    for index in indices:
        yield from _occurrences(node[index], candidates, path+(index,))


def _replace(node, path, replacement):
    if not path:
        return replacement
    result = list(node)
    result[path[0]] = _replace(node[path[0]], path[1:], replacement)
    return result


def _references(node, definitions):
    pending, result = [node], set()
    while pending:
        value = pending.pop()
        if isinstance(value, str):
            name = backend.syntax._symbol(value)
            if name in definitions:
                result.add(name)
        else:
            pending.extend((value[1],) if value[0] == '!' else value[1:])
    return result


def reduce_circuit(text, *, max_degree=2, max_nodes=32, preserve_symbols=()):
    """Return ``(equivalent_smt2, audit)`` under a deterministic local policy.

    A budget is a cap on newly substituted expressions. Original expressions
    already exceeding it remain unchanged, and are counted explicitly. All
    original declarations survive, including unused physical/root/rotor names.
    ``preserve_symbols`` additionally keeps requested *defined* names available
    for downstream model requests. No optical evaluation or solver is called.
    """
    if not isinstance(text, str) or not text.strip():
        raise ValueError('Expected nonempty exact SMT-LIB input')
    for name, value in (('max_degree', max_degree), ('max_nodes', max_nodes)):
        if type(value) is not int or value < 1:
            raise ValueError(name+' must be a positive integer')
    if (not isinstance(preserve_symbols, (tuple, list)) or
            any(not isinstance(s, str) or not s for s in preserve_symbols)):
        raise ValueError('preserve_symbols must be a list/tuple of symbol names')
    preserve = sorted(set(backend.syntax._symbol(s) for s in preserve_symbols))
    commands = backend._parse_commands(text)
    validation = backend.syntax.validate_commands(commands)
    if any(s not in validation['declared_sorts'] for s in preserve):
        raise ValueError('Every preserved symbol must exist in the input')

    candidates, constants, rewritten, definitions, definition_info = {}, {}, [], {}, {}
    trace = hashlib.sha256()
    substitutions = original_over_budget = 0
    original_declarations, original_assertions = [], []
    original_real_definitions = original_boolean_definitions = 0

    def rewrite(body, command_index):
        nonlocal substitutions, original_over_budget
        before = _info(body, constants)
        if before.nodes > max_nodes or before.degree > max_degree:
            original_over_budget += 1
            return body, before
        result, current = body, before
        for path, name in _occurrences(body, candidates):
            proposal = _replace(result, path, candidates[name])
            proposed_info = _info(proposal, constants)
            if proposed_info.nodes > max_nodes or proposed_info.degree > max_degree:
                continue
            result, current = proposal, proposed_info
            substitutions += 1
            trace.update(json.dumps([command_index, list(path), name], separators=(',', ':')).encode()+b'\n')
        return result, current

    for index, command in enumerate(commands):
        op = command[0]
        if op in ('declare-fun', 'declare-const'):
            original_declarations.append(backend._render(command))
        elif op == 'define-fun':
            name, sort = backend.syntax._symbol(command[1]), command[3]
            body, info = rewrite(command[4], index)
            command = command[:4]+[body]
            constants[name] = info.constant
            if sort == 'Real':
                original_real_definitions += 1
                definitions[name] = command
                definition_info[name] = info
                if info.polynomial and info.nodes <= max_nodes and info.degree <= max_degree:
                    candidates[name] = body
            else:
                original_boolean_definitions += 1
        elif op == 'assert':
            original_assertions.append(backend._render(command))
            body, _ = rewrite(command[1], index)
            command = ['assert', body]
        rewritten.append(command)

    # Roots include every assertion and every retained Bool definition. Real
    # helpers not reaching these roots (or an explicit preserved name) are dead.
    live = set(preserve).intersection(definitions)
    for command in rewritten:
        if command[0] == 'assert':
            live.update(_references(command[1], definitions))
        elif command[0] == 'define-fun' and command[3] == 'Bool':
            live.update(_references(command[4], definitions))
    pending = list(live)
    while pending:
        name = pending.pop()
        for dependency in _references(definitions[name][4], definitions)-live:
            live.add(dependency)
            pending.append(dependency)
    output = [c for c in rewritten if not (c[0] == 'define-fun' and c[3] == 'Real'
              and backend.syntax._symbol(c[1]) not in live)]
    result = '\n'.join(backend._render(c) for c in output)+'\n'
    output_validation = backend.syntax.validate_commands(output)
    output_declarations = [backend._render(c) for c in output if c[0] in ('declare-fun', 'declare-const')]
    output_assertions = [backend._render(c) for c in output if c[0] == 'assert']
    if original_declarations != output_declarations or len(original_assertions) != len(output_assertions):
        raise AssertionError('Circuit reduction changed declarations/assertion accounting')
    removed = sorted(set(definitions)-live)
    retained_info = [definition_info[name] for name in live]
    audit = dict(schema='exact_bounded_circuit_substitution.v1',
        input_sha256=_sha(text.encode()), output_sha256=_sha(result.encode()),
        source_hashes=source_hashes(),
        policy=dict(max_degree=max_degree, max_nodes=max_nodes, preserve_symbols=preserve,
            occurrence_order='original command order, then left-to-right original leaves',
            degree_scope='local syntactic polynomial degree; retained nonconstant Real helpers have degree one',
            node_scope='operators and leaves; expression annotations include their attribute tokens'),
        input_bytes=len(text.encode()), output_bytes=len(result.encode()),
        original_declared_constants=len(original_declarations),
        original_declared_constants_sha256=_sha('\n'.join(original_declarations).encode()),
        original_real_definitions=original_real_definitions,
        retained_real_definitions=len(live), removed_real_definitions=len(removed),
        boolean_definitions_preserved=original_boolean_definitions,
        resulting_lifted_real_variables=sum(c[-1] == 'Real' for c in output
            if c[0] in ('declare-fun', 'declare-const'))+len(live),
        substitution_occurrences=substitutions, rewrite_trace_sha256=trace.hexdigest(),
        removed_names_sha256=_sha('\n'.join(removed).encode()),
        original_expressions_over_policy_budget=original_over_budget,
        max_retained_definition_nodes=max((i.nodes for i in retained_info), default=0),
        max_retained_definition_local_degree=max((i.degree for i in retained_info), default=0),
        original_assertion_count=len(original_assertions), resulting_assertion_count=len(output_assertions),
        original_assertions_sha256=_sha('\n'.join(original_assertions).encode()),
        resulting_assertions_sha256=_sha('\n'.join(output_assertions).encode()),
        input_validated_nodes=validation['validated_syntax_nodes'],
        output_validated_nodes=output_validation['validated_syntax_nodes'],
        all_original_declared_variables_retained=True, every_original_assertion_retained_by_exact_substitution=True,
        original_prior_and_guards_preserved=True, unique_extension_for_removed_helpers=True,
        same_feasible_set_on_original_declared_variables=True, approximation_introduced=False,
        optical_forward_evaluations=0, inverse_optimizer_calls=0, solver_calls=0)
    return result, audit


def verify_reduction(original, reduced, audit):
    """Recompute the pass and all bindings; reject edited query/policy/evidence."""
    if not isinstance(audit, dict) or audit.get('schema') != 'exact_bounded_circuit_substitution.v1':
        raise ValueError('Unsupported circuit audit')
    policy = audit.get('policy', {})
    expected, fresh = reduce_circuit(original, max_degree=policy.get('max_degree'),
        max_nodes=policy.get('max_nodes'), preserve_symbols=policy.get('preserve_symbols'))
    if expected != reduced or fresh != audit:
        raise ValueError('Circuit reduction or audit does not match exact deterministic replay')
    return dict(verified=True, input_sha256=fresh['input_sha256'], output_sha256=fresh['output_sha256'],
                source_hashes=fresh['source_hashes'])
