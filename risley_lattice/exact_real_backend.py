"""Bounded exact real-polynomial decisions through an isolated Z3 process.

Public API: solve_smt2(text, logic='QF_NRA' or 'NRA', model_names=[...], ...).
QF_NRA selects qfnra-nlsat; NRA selects Z3's quantified nonlinear-real solver.
Only polynomial real/Boolean formulas are accepted. Division by an exact
nonzero rational constant is allowed; variable division, nonintegral powers,
integer variables, uninterpreted functions and transcendental operations are
rejected. Positive-root branches must be supplied as polynomial guards.

SAT values are exact rationals or Z3 algebraic root objects, never decimal
approximations. UNSAT is a trusted exact-solver result, not an independently
checked proof. Finite resource budgets may return UNKNOWN. This is a decision
backend, not an optical encoder or a claim of feasible full18 inverse runtime.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
Z3_DIRECTORY = ROOT/'.codex-deps/z3_exact'
TOKEN = re.compile(r'\s+|;[^\n]*|\|[^|]*\||"(?:""|[^"])*"|[()]|[^\s();|"\x00]+')
ALLOWED_COMMANDS = frozenset(('set-logic', 'declare-const', 'declare-fun', 'define-fun', 'assert'))


def _positive_integer(value, label):
    if type(value) is not int or value <= 0:
        raise ValueError(label+' must be a positive integer')
    return value


def _load_z3():
    if not Z3_DIRECTORY.is_dir():
        raise ImportError('Isolated z3-solver dependency is unavailable')
    sys.path.insert(0, str(Z3_DIRECTORY))
    import z3
    if not Path(z3.__file__).resolve().is_relative_to(Z3_DIRECTORY.resolve()):
        raise ImportError('Refusing a Z3 installation outside the isolated dependency directory')
    return z3


def _symbol(token):
    return token[1:-1] if token.startswith('|') and token.endswith('|') else token


def _commands(text, logic):
    """Check top-level commands without executing SMT options or commands."""
    depth = 0
    prefix = []
    position = 0
    declarations = {}
    assertion_count = 0
    for match in TOKEN.finditer(text):
        if match.start() != position:
            raise ValueError('Malformed SMT-LIB token')
        position = match.end()
        token = match.group()
        if token.isspace() or token.startswith(';'):
            continue
        if depth == 0:
            if token != '(':
                raise ValueError('Expected a top-level SMT-LIB command')
            prefix = []
        if len(prefix) < 12:
            prefix.append(token)
        if token == '(':
            depth += 1
        elif token == ')':
            depth -= 1
        if depth < 0:
            raise ValueError('Unbalanced SMT-LIB command')
        if depth == 0:
            if len(prefix) < 3 or prefix[1] not in ALLOWED_COMMANDS:
                raise ValueError('Unsupported SMT-LIB command: '+str(prefix[1:2]))
            command = prefix[1]
            if command == 'set-logic' and prefix != ['(', 'set-logic', logic, ')']:
                raise ValueError('SMT-LIB set-logic must match the explicit backend logic')
            if command == 'declare-const':
                if len(prefix) != 5 or prefix[3] not in ('Real', 'Bool'):
                    raise ValueError('Only Real or Bool constants may be declared')
                declarations[_symbol(prefix[2])] = prefix[3]
            elif command == 'declare-fun':
                if len(prefix) != 7 or prefix[3:5] != ['(', ')'] or prefix[5] not in ('Real', 'Bool'):
                    raise ValueError('Only nullary Real or Bool declarations are allowed')
                declarations[_symbol(prefix[2])] = prefix[5]
            elif command == 'assert':
                assertion_count += 1
    if position != len(text) or depth != 0:
        raise ValueError('Unterminated SMT-LIB input')
    if assertion_count == 0:
        raise ValueError('At least one assertion is required')
    return declarations


def _rational(z3, value):
    if z3.is_int_value(value):
        return value.as_long(), 1
    if z3.is_rational_value(value):
        return value.numerator_as_long(), value.denominator_as_long()
    raise ValueError('Expected an exact rational numeral')


def _validate_polynomial_formula(z3, assertions, quantified):
    """Reject formulas outside real polynomial arithmetic before solving."""
    arithmetic_ops = {z3.Z3_OP_ADD, z3.Z3_OP_SUB, z3.Z3_OP_UMINUS, z3.Z3_OP_MUL}
    boolean_ops = {z3.Z3_OP_TRUE, z3.Z3_OP_FALSE, z3.Z3_OP_AND, z3.Z3_OP_OR,
                   z3.Z3_OP_NOT, z3.Z3_OP_IMPLIES, z3.Z3_OP_IFF, z3.Z3_OP_XOR}
    comparisons = {z3.Z3_OP_EQ, z3.Z3_OP_DISTINCT, z3.Z3_OP_LT,
                   z3.Z3_OP_LE, z3.Z3_OP_GT, z3.Z3_OP_GE}
    pending = list(assertions)
    visited = set()
    quantifier_count = 0
    while pending:
        expression = pending.pop()
        identity = expression.get_id()
        if identity in visited:
            continue
        visited.add(identity)
        if z3.is_quantifier(expression):
            if not quantified or expression.is_lambda():
                raise ValueError('Quantifiers require explicit NRA logic; lambdas are unsupported')
            if any(expression.var_sort(i).kind() != z3.Z3_REAL_SORT
                   for i in range(expression.num_vars())):
                raise ValueError('Quantified variables must be Real')
            quantifier_count += 1
            pending.append(expression.body())
            continue
        if z3.is_var(expression):
            if expression.sort().kind() != z3.Z3_REAL_SORT:
                raise ValueError('Bound variables must be Real')
            continue
        if z3.is_rational_value(expression) or z3.is_int_value(expression) or z3.is_algebraic_value(expression):
            continue
        if not z3.is_app(expression):
            raise ValueError('Unsupported formula object')
        kind = expression.decl().kind()
        if kind == z3.Z3_OP_UNINTERPRETED:
            if expression.num_args() or expression.sort().kind() not in (z3.Z3_REAL_SORT, z3.Z3_BOOL_SORT):
                raise ValueError('Only nullary Real/Bool symbols are supported')
        elif kind in arithmetic_ops:
            if expression.sort().kind() != z3.Z3_REAL_SORT:
                raise ValueError('Non-real arithmetic is unsupported')
        elif kind == z3.Z3_OP_TO_REAL:
            if not z3.is_int_value(expression.arg(0)):
                raise ValueError('Integer expressions are unsupported')
        elif kind == z3.Z3_OP_DIV:
            denominator = z3.simplify(expression.arg(1))
            numerator, _ = _rational(z3, denominator)
            if numerator == 0:
                raise ValueError('Division by zero is unsupported')
        elif kind == z3.Z3_OP_POWER:
            power, denominator = _rational(z3, z3.simplify(expression.arg(1)))
            if denominator != 1 or power < 0:
                raise ValueError('Only nonnegative integer polynomial powers are supported')
        elif kind == z3.Z3_OP_ITE:
            if expression.sort().kind() not in (z3.Z3_REAL_SORT, z3.Z3_BOOL_SORT):
                raise ValueError('ITE branches must be real polynomials or Boolean formulas')
        elif kind not in boolean_ops | comparisons:
            raise ValueError('Unsupported non-polynomial operation: '+str(expression.decl().name()))
        pending.extend(expression.children())
    return dict(validated_ast_nodes=len(visited), quantifier_count=quantifier_count)


def _exact_model_value(z3, value):
    value = z3.simplify(value)
    if z3.is_rational_value(value):
        numerator, denominator = _rational(z3, value)
        return dict(kind='rational', numerator=numerator, denominator=denominator, smt2=value.sexpr())
    if z3.is_algebraic_value(value):
        coefficients = [list(_rational(z3, coefficient)) for coefficient in value.poly()]
        return dict(kind='real_algebraic', polynomial_coefficients_low_to_high=coefficients,
                    z3_root_index=value.index(), smt2=value.sexpr())
    raise ValueError('Solver did not supply an exact real algebraic model value')


def _exception_status(phase, exception):
    # Resource exhaustion can happen during parsing as well as solver.check().
    # It says nothing about whether the polynomial input itself is valid.
    message = str(exception).lower()
    resource = isinstance(exception, MemoryError) or any(
        word in message for word in ('memory', 'timeout', 'canceled', 'cancelled', 'resource limit'))
    return 'unknown' if phase != 'validation' or resource else 'invalid'


def _worker(request):
    start = time.monotonic()
    text = request['text']
    logic = request['logic']
    model_names = request['model_names']
    common = dict(logic=logic, input_sha256=hashlib.sha256(text.encode()).hexdigest(),
                  independent_unsat_proof=False, optical_forward_evaluations=0,
                  inverse_optimizer_calls=0, archive_records_read=0)
    try:
        z3 = _load_z3()
    except ImportError as exc:
        return dict(common, status='unavailable', reason=str(exc))
    common['z3_version'] = z3.get_full_version()
    common['z3_module'] = str(Path(z3.__file__).resolve())
    phase = 'validation'
    try:
        declarations = _commands(text, logic)
        if any(declarations.get(name) != 'Real' for name in model_names):
            raise ValueError('Every requested model name must be a declared Real constant')
        context = z3.Context(proof=False)
        assertions = z3.parse_smt2_string(text, ctx=context)
        validation = _validate_polynomial_formula(z3, assertions, quantified=(logic == 'NRA'))
        phase = 'solver'
        if logic == 'QF_NRA':
            tactic = z3.With(z3.Tactic('qfnra-nlsat', ctx=context), zero_accuracy=0,
                             randomize=False, seed=0, max_memory=request['memory_mb'])
            solver = tactic.solver()
            solver.set(timeout=request['timeout_ms'])
            procedure = 'qfnra-nlsat'
        else:
            solver = z3.SolverFor('NRA', ctx=context)
            solver.set(timeout=request['timeout_ms'], max_memory=request['memory_mb'],
                       zero_accuracy=0, randomize=False, seed=0, random_seed=0)
            procedure = 'NRA/nlqsat'
        solver.add(*assertions)
        status = solver.check()
        result = dict(common, status=str(status), procedure=procedure, validation=validation,
                      exact_arithmetic=True, zero_accuracy=0, randomized_witnesses=False,
                      timeout_ms=request['timeout_ms'], z3_memory_limit_mb=request['memory_mb'],
                      memory_limit_scope='Z3 solver allocations; Python parsing/process overhead is not an OS memory quota.',
                      proof_status='Trusted Z3 exact decision; no independently checked UNSAT proof.',
                      seconds=time.monotonic()-start)
        if status == z3.sat:
            model = solver.model()
            result['model'] = {name: _exact_model_value(z3, model.eval(z3.Real(name, ctx=context),
                                                                     model_completion=True))
                               for name in model_names}
            result['model_exact_smt2'] = model.sexpr()
            result['model_completion_used'] = True
        elif status == z3.unknown:
            result['reason'] = solver.reason_unknown()
        return result
    except (ValueError, MemoryError, z3.Z3Exception) as exc:
        return dict(common, status=_exception_status(phase, exc),
                    reason=type(exc).__name__+': '+str(exc),
                    seconds=time.monotonic()-start)


def solve_smt2(text, *, logic, model_names=(), timeout_ms=10000, memory_mb=512, hard_wall_seconds=20):
    """Return a JSON-compatible exact decision report in a bounded child.

    Legal commands: set-logic, declare-const, nullary declare-fun, define-fun,
    assert. Do not include check-sat, get-model, options or external commands.
    All requested models are declared Real constants. Input decimal literals
    denote exact rationals, not binary floating acquisition intervals.

    Resource controls interrupt rather than approximate the decision: a valid
    formula can return unknown. The hard wall includes dependency load, parse,
    solve and serialization; the Z3 timeout applies to solver.check().
    """
    if not isinstance(text, str) or not text.strip():
        raise ValueError('A nonempty SMT-LIB string is required')
    if logic not in ('QF_NRA', 'NRA'):
        raise ValueError('Explicit logic must be QF_NRA or NRA')
    model_names = tuple(model_names)
    if any(not isinstance(name, str) or not name for name in model_names) or len(set(model_names)) != len(model_names):
        raise ValueError('Requested model names must be distinct nonempty strings')
    _positive_integer(timeout_ms, 'timeout_ms')
    _positive_integer(memory_mb, 'memory_mb')
    _positive_integer(hard_wall_seconds, 'hard_wall_seconds')
    if hard_wall_seconds > 60:
        raise ValueError('This bounded backend limits the hard wall to at most60seconds')
    request = dict(text=text, logic=logic, model_names=list(model_names), timeout_ms=timeout_ms,
                   memory_mb=memory_mb, hard_wall_seconds=hard_wall_seconds)
    child = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), '--worker'],
                             stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                             text=True, cwd=ROOT,
                             creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    started = time.monotonic()
    try:
        stdout, stderr = child.communicate(json.dumps(request), timeout=hard_wall_seconds)
    except subprocess.TimeoutExpired:
        child.kill()
        stdout, stderr = child.communicate()
        return dict(status='unknown', reason='external hard-wall limit', logic=logic,
                    hard_wall_seconds=hard_wall_seconds, seconds=time.monotonic()-started,
                    input_sha256=hashlib.sha256(text.encode()).hexdigest(),
                    independent_unsat_proof=False)
    if child.returncode:
        return dict(status='unknown', reason='Backend process failed', exit_code=child.returncode,
                    diagnostic=stderr[-4000:], input_sha256=hashlib.sha256(text.encode()).hexdigest(),
                    independent_unsat_proof=False)
    try:
        result = json.loads(stdout)
    except json.JSONDecodeError:
        return dict(status='unknown', reason='Backend did not return a valid exact decision report',
                    diagnostic=(stderr+'\n'+stdout)[-4000:], independent_unsat_proof=False)
    result['process_seconds'] = time.monotonic()-started
    result['hard_wall_seconds'] = hard_wall_seconds
    return result


def main():
    if sys.argv[1:] == ['--worker']:
        request = json.loads(sys.stdin.read())
        print(json.dumps(_worker(request)), flush=True)
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('smt2_file', type=Path)
    parser.add_argument('--logic', required=True, choices=('QF_NRA', 'NRA'))
    parser.add_argument('--names', nargs='*', default=[])
    parser.add_argument('--timeout-ms', type=int, default=10000)
    parser.add_argument('--memory-mb', type=int, default=512)
    parser.add_argument('--hard-wall-seconds', type=int, default=20)
    args = parser.parse_args()
    print(json.dumps(solve_smt2(args.smt2_file.read_text(encoding='utf-8'), logic=args.logic,
                                model_names=args.names, timeout_ms=args.timeout_ms,
                                memory_mb=args.memory_mb, hard_wall_seconds=args.hard_wall_seconds),
                     indent=2), flush=True)


if __name__ == '__main__':
    main()
