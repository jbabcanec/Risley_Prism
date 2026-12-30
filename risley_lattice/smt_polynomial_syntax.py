"""Typed exact syntax validation for a restricted QF_NRA polynomial circuit.

All unknowns are nullary Real/Bool symbols. Constants use exact rational
arithmetic; division is allowed only by a provably constant nonzero rational,
and powers only by constant nonnegative integers. No quantifiers, local
binders, integer unknowns, transcendental functions or unknown operators are
accepted. A subsequent Z3 parse remains the final SMT syntax/type check.

This validates parsed S-expressions without hundreds of thousands of Python
to Z3 API calls. Failure/resource exhaustion never authorizes a decision.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction as Q
import re


NUMERAL = re.compile(r'-?[0-9]+(?:\.[0-9]+)?\Z')
MAX_CONSTANT_BITS = 65536


@dataclass(frozen=True)
class _Value:
    sort: str
    constant: object = None


def _symbol(value):
    if not isinstance(value, str):
        raise ValueError('A symbol must be an SMT token')
    return value[1:-1] if value.startswith('|') and value.endswith('|') else value


def _bounded(value):
    if isinstance(value, Q) and max(value.numerator.bit_length(), value.denominator.bit_length()) > MAX_CONSTANT_BITS:
        raise MemoryError('Exact constant-folding arithmetic exceeds the declared bit budget')
    return value


def validate_commands(commands):
    """Validate a parsed command list; return counts and declared sorts.

    Exact constant-only integer expressions are admitted as rational constants;
    no variable may have integer sort. This is still real polynomial arithmetic.
    """
    known, nodes, assertions, definitions = {}, 0, 0, 0
    rational_divisions, integer_powers = 0, 0

    def arity(op, args, count=None, minimum=None):
        if (count is not None and len(args) != count) or (minimum is not None and len(args) < minimum):
            raise ValueError('Wrong arity for '+op)

    def kinds(values, expected):
        if any(v.sort != expected for v in values):
            raise ValueError('Expected '+expected+' operands')

    def expression(node):
        nonlocal nodes, rational_divisions, integer_powers
        nodes += 1
        if isinstance(node, str):
            if node in ('true', 'false'):
                return _Value('Bool', node == 'true')
            if NUMERAL.fullmatch(node):
                return _Value('Real', _bounded(Q(node)))
            name = _symbol(node)
            if name not in known:
                raise ValueError('Unknown or forward-referenced symbol: '+name)
            return known[name]
        if not isinstance(node, list) or not node or not isinstance(node[0], str):
            raise ValueError('Malformed polynomial expression')
        op, args = node[0], node[1:]
        if op == '!':
            if len(args) != 3 or args[1] != ':named' or not isinstance(args[2], str):
                raise ValueError('Only a named expression annotation is allowed')
            return expression(args[0])
        if op not in ('+', '-', '*', '/', '^', 'to_real', 'ite', '=', 'distinct',
                      '<', '<=', '>', '>=', 'and', 'or', 'not', '=>', 'xor'):
            raise ValueError('Unsupported polynomial/Boolean operator: '+op)
        values = [expression(arg) for arg in args]
        if op in ('+', '-', '*', '/', '^', 'to_real'):
            kinds(values, 'Real')
            if op in ('+', '*'):
                arity(op, args, minimum=2)
            elif op == '-':
                arity(op, args, minimum=1)
            else:
                arity(op, args, count=1 if op == 'to_real' else 2)
            constants = [v.constant for v in values]
            if op == '/':
                denominator = constants[1]
                if denominator is None or not denominator:
                    raise ValueError('Division requires an exact constant nonzero rational denominator')
                rational_divisions += 1
                return _Value('Real', None if constants[0] is None else _bounded(constants[0]/denominator))
            if op == '^':
                exponent = constants[1]
                if exponent is None or exponent.denominator != 1 or exponent < 0:
                    raise ValueError('Polynomial exponent must be a nonnegative integer constant')
                integer_powers += 1
                if constants[0] is None:
                    return _Value('Real')
                base, n = constants[0], exponent.numerator
                if base not in (0, 1, -1) and n*max(base.numerator.bit_length(), base.denominator.bit_length()) > MAX_CONSTANT_BITS:
                    raise MemoryError('Constant power exceeds the declared arithmetic bit budget')
                return _Value('Real', _bounded(base**n))
            if op == 'to_real':
                if constants[0] is None or constants[0].denominator != 1:
                    raise ValueError('to_real is supported only on an integer constant')
                return _Value('Real', constants[0])
            if any(v is None for v in constants):
                return _Value('Real')
            if op == '+':
                result = sum(constants, Q(0))
            elif op == '-':
                result = -constants[0] if len(constants) == 1 else constants[0]-sum(constants[1:], Q(0))
            else:
                result = Q(1)
                for value in constants:
                    result = _bounded(result*value)
            return _Value('Real', _bounded(result))
        if op in ('<', '<=', '>', '>='):
            arity(op, args, minimum=2)
            kinds(values, 'Real')
            return _Value('Bool')
        if op in ('=', 'distinct'):
            arity(op, args, minimum=2)
            if len({v.sort for v in values}) != 1:
                raise ValueError('Equality/distinct operands must have matching sorts')
            return _Value('Bool')
        if op == 'ite':
            arity(op, args, count=3)
            if values[0].sort != 'Bool' or values[1].sort != values[2].sort:
                raise ValueError('ite requires a Boolean condition and equal branch sorts')
            selected = values[1 if values[0].constant else 2] if values[0].constant is not None else None
            return _Value(values[1].sort, selected.constant if selected is not None else None)
        if op == 'not':
            arity(op, args, count=1)
        elif op == '=>':
            arity(op, args, count=2)
        elif op in ('and', 'or', 'xor'):
            arity(op, args, minimum=2)
        kinds(values, 'Bool')
        return _Value('Bool')

    for command in commands:
        if not isinstance(command, list) or not command or not isinstance(command[0], str):
            raise ValueError('Malformed top-level SMT command')
        op = command[0]
        if op == 'set-logic':
            if command != ['set-logic', 'QF_NRA']:
                raise ValueError('Only QF_NRA logic is supported')
        elif op in ('declare-fun', 'declare-const'):
            if op == 'declare-fun':
                if len(command) != 4 or command[2] != []:
                    raise ValueError('Only nullary declarations are allowed')
                sort = command[3]
            else:
                if len(command) != 3:
                    raise ValueError('Malformed constant declaration')
                sort = command[2]
            name = _symbol(command[1])
            if sort not in ('Real', 'Bool') or name in known:
                raise ValueError('Only fresh Real/Bool symbols may be declared')
            known[name] = _Value(sort)
        elif op == 'define-fun':
            if len(command) != 5 or command[2] != [] or command[3] not in ('Real', 'Bool'):
                raise ValueError('Only nullary Real/Bool definitions are allowed')
            name = _symbol(command[1])
            if name in known:
                raise ValueError('Repeated definition symbol')
            value = expression(command[4])
            if value.sort != command[3]:
                raise ValueError('Definition body has the wrong sort')
            known[name] = value
            definitions += 1
        elif op == 'assert':
            if len(command) != 2 or expression(command[1]).sort != 'Bool':
                raise ValueError('Every assertion must have Boolean sort')
            assertions += 1
        else:
            raise ValueError('Unsupported SMT command: '+op)
    if not assertions:
        raise ValueError('At least one assertion is required')
    return dict(validation_method='typed_exact_polynomial_syntax', validated_syntax_nodes=nodes,
        quantifier_count=0, assertions=assertions, definitions=definitions,
        constant_rational_divisions=rational_divisions, nonnegative_integer_powers=integer_powers,
        declared_sorts={name: value.sort for name, value in known.items()},
        all_unknowns_real_or_boolean=True, no_variable_division=True,
        constant_fold_bit_budget=MAX_CONSTANT_BITS)
