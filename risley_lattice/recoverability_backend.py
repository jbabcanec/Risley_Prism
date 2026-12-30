"""Exact QF_NRA decisions while retaining the polynomial circuit helpers.

The frozen exact_real_backend supplies input validators, the pinned Z3 loader
and exact algebraic model serialization. This adapter omits solve-eqs and
NLSAT variable inlining. Definitional lifting preserves every original guard.
UNSAT remains trusted exact-Z3 evidence, not an independent proof object.

solve_smt2 always supervises a bounded child. A separately supervised --worker
can explicitly request mode='complete': no solver timeout is installed, but
memory/process/resource failures still mean UNKNOWN. It emits flushed JSONL
phase records and one final result; it is not a promise of practical runtime.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import re
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location('_recoverability_frozen_backend',
                                              Path(__file__).with_name('exact_real_backend.py'))
legacy = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(legacy)
_syntax_spec = importlib.util.spec_from_file_location('_recoverability_polynomial_syntax',
    Path(__file__).with_name('smt_polynomial_syntax.py'))
syntax = importlib.util.module_from_spec(_syntax_spec)
sys.modules[_syntax_spec.name] = syntax
_syntax_spec.loader.exec_module(syntax)
_NUMERAL = re.compile(r'-?[0-9]+(?:\.[0-9]+)?\Z')
_OPS = frozenset(('+', '-', '*', '/', '^', 'ite', '=', 'distinct', '<', '<=', '>', '>=',
                  'and', 'or', 'not', '=>', 'xor', 'to_real'))


def _sha(value):
    return hashlib.sha256(value).hexdigest()


def source_hashes():
    return {str(p.relative_to(ROOT)): _sha(p.read_bytes()) for p in
            (Path(__file__).resolve(), Path(legacy.__file__).resolve(), Path(syntax.__file__).resolve())}


def _parse_commands(text):
    """Parse the existing SMT token grammar without evaluating expressions."""
    stack, commands, position = [], [], 0
    for match in legacy.TOKEN.finditer(text):
        if match.start() != position:
            raise ValueError('Malformed SMT token')
        position = match.end()
        token = match.group()
        if token.isspace() or token.startswith(';'):
            continue
        if token == '(':
            stack.append([])
        elif token == ')':
            if not stack:
                raise ValueError('Unmatched closing parenthesis')
            item = stack.pop()
            (stack[-1] if stack else commands).append(item)
        else:
            if not stack:
                raise ValueError('Expected a top-level command')
            stack[-1].append(token)
    if position != len(text) or stack:
        raise ValueError('Incomplete SMT input')
    return commands


def _render(node):
    return '('+' '.join(_render(v) for v in node)+')' if isinstance(node, list) else node


def _definition_dependencies(body, known):
    """Definitions may refer only to previous constants/definitions.

    This rejects recursive or forward references that declaring a fresh helper
    before its equality would otherwise turn from invalid input into a query.
    Local binders and nonnullary functions are outside this circuit grammar.
    """
    pending, dependencies = [body], set()
    while pending:
        value = pending.pop()
        if isinstance(value, list):
            if not value or not isinstance(value[0], str) or value[0] not in _OPS:
                raise ValueError('Unsupported operator or binder in a lifted definition')
            pending.extend(value[1:])
        elif value in ('true', 'false') or _NUMERAL.fullmatch(value):
            continue
        elif legacy._symbol(value) in known:
            dependencies.add(legacy._symbol(value))
        else:
            raise ValueError('Definition references an undeclared, recursive or future symbol: '+value)
    return sorted(dependencies)


def lift_definitions(text):
    """Return (equivalent_smt2, audit) using only exact graph equalities.

    Every nullary Real definition d=f(previous constants) becomes a fresh Real
    declaration and d=f. The audited acyclic dependency order gives exactly one
    extension of each assignment to original variables. Original assertions,
    strict inequalities, algebraic root isolators and prior caps are retained.
    """
    if not isinstance(text, str) or not text.strip():
        raise ValueError('Expected nonempty SMT-LIB input')
    legacy._commands(text, 'QF_NRA')
    commands = _parse_commands(text)
    known, output, lifted, assertions = set(), [], [], []
    for command in commands:
        if not command or not isinstance(command[0], str):
            raise ValueError('Malformed top-level command')
        op = command[0]
        if op in ('declare-fun', 'declare-const', 'define-fun'):
            name = legacy._symbol(command[1])
            if name in known:
                raise ValueError('Repeated symbol before lifting: '+name)
            if op == 'define-fun':
                if len(command) != 5 or command[2] != [] or command[3] not in ('Real', 'Bool'):
                    raise ValueError('Only nullary Real/Bool polynomial definitions are supported')
                dependencies = _definition_dependencies(command[4], known)
                if command[3] == 'Real':
                    output.extend((['declare-fun', command[1], [], 'Real'],
                                   ['assert', ['=', command[1], command[4]]]))
                    lifted.append(dict(name=name, dependencies=dependencies,
                                       body_sha256=_sha(_render(command[4]).encode())))
                else:
                    output.append(command)
            else:
                output.append(command)
            known.add(name)
        else:
            output.append(command)
        if op == 'assert':
            assertions.append(_render(command))
    result = '\n'.join(_render(c) for c in output)+'\n'
    retained = [_render(c) for c in output if c[0] == 'assert']
    # Exactly the added helper equalities plus every original assertion.
    if len(retained) != len(assertions)+len(lifted):
        raise AssertionError('Lifting changed the assertion accounting')
    # The construction above carries original command objects verbatim.
    audit = dict(schema='exact_acyclic_definition_lifting.v1',
        original_sha256=_sha(text.encode()), lifted_sha256=_sha(result.encode()),
        lifted_real_definitions=len(lifted), lifted=lifted,
        original_assertion_count=len(assertions), resulting_assertion_count=len(retained),
        original_assertions_sha256=_sha('\n'.join(assertions).encode()),
        original_assertions_preserved=True, original_prior_and_guards_preserved=True,
        unique_extension_for_every_original_assignment=True,
        acyclic_prior_symbol_dependencies_checked=True, approximation_introduced=False)
    return result, audit


def _runtime(z3):
    package = Path(z3.__file__).resolve().parent
    libraries = sorted(p for p in (package/'lib').glob('*z3*') if p.is_file())
    return dict(z3_version=z3.get_full_version(), z3_module=str(Path(z3.__file__).resolve()),
        z3_library_sha256={str(p.relative_to(ROOT)): _sha(p.read_bytes()) for p in libraries},
        python_version=sys.version, python_executable=sys.executable)


def _worker(request, emit=lambda event: None):
    started, phase = time.monotonic(), 'validation'
    common = dict(status='invalid', logic='QF_NRA', independent_unsat_proof=False,
                  source_hashes=source_hashes(), optical_forward_evaluations=0,
                  inverse_optimizer_calls=0, archive_records_read=0)

    def mark(name):
        nonlocal phase
        phase = name
        emit(dict(event='phase', phase=name, seconds=time.monotonic()-started))

    try:
        text = request['text']
        if not isinstance(text, str) or not text.strip() or request.get('logic', 'QF_NRA') != 'QF_NRA':
            raise ValueError('Only a nonempty exact QF_NRA query is supported')
        common['input_sha256'] = _sha(text.encode())
        mode = request.get('mode', 'bounded')
        if mode not in ('bounded', 'complete'):
            raise ValueError('mode must be bounded or complete')
        memory = legacy._positive_integer(request.get('memory_mb', 512), 'memory_mb')
        timeout = request.get('timeout_ms', 10000) if mode == 'bounded' else None
        if mode == 'bounded':
            legacy._positive_integer(timeout, 'timeout_ms')
        elif request.get('timeout_ms') is not None:
            raise ValueError('Complete worker mode requires omitted/null timeout_ms')
        names = request.get('model_names', [])
        if (not isinstance(names, (list, tuple)) or any(not isinstance(n, str) or not n for n in names)
                or len(set(names)) != len(names)):
            raise ValueError('model_names must be distinct nonempty strings')
        if type(request.get('lift', True)) is not bool:
            raise ValueError('lift must be Boolean')
        mark('lifting')
        if request.get('lift', True):
            submitted, audit = lift_definitions(text)
        else:
            legacy._commands(text, 'QF_NRA')
            submitted, audit = text, None
        common.update(submitted_sha256=_sha(submitted.encode()), lifting=audit,
                      mode=mode, solver_timeout_ms=timeout, solver_timeout_disabled=mode == 'complete',
                      z3_memory_limit_mb=memory,
                      memory_limit_scope='Z3 allocations only; process overhead is not an OS quota',
                      guaranteed_completion_or_wall_time=False)
        mark('loading')
        z3 = legacy._load_z3()
        common.update(_runtime(z3))
        mark('parsing')
        declarations = legacy._commands(submitted, 'QF_NRA')
        if any(declarations.get(name) != 'Real' for name in names):
            raise ValueError('Every requested model name must be a declared Real constant')
        ctx = z3.Context(proof=False)
        assertions = z3.parse_smt2_string(submitted, ctx=ctx)
        mark('validation')
        validation = syntax.validate_commands(_parse_commands(submitted))
        declared = validation.pop('declared_sorts')
        validation['declared_real_constants'] = sum(v == 'Real' for v in declared.values())
        validation['declared_boolean_constants'] = sum(v == 'Bool' for v in declared.values())
        # The typed polynomial grammar has now been checked using exact
        # rationals, and Z3 has independently parsed its sorts/syntax. Avoid
        # repeating hundreds of thousands of per-node Python/Z3 FFI calls.
        common['validation'] = validation
        mark('solving')
        tactic = z3.Then(z3.Tactic('simplify', ctx=ctx), z3.Tactic('tseitin-cnf', ctx=ctx),
            z3.With(z3.Tactic('nlsat', ctx=ctx), zero_accuracy=0, inline_vars=False,
                    randomize=False, shuffle_vars=False, reorder=True, seed=0, max_memory=memory))
        solver = tactic.solver()
        if timeout is not None:
            solver.set(timeout=timeout)
        solver.add(*assertions)
        outcome = solver.check()
        common.update(status=str(outcome), procedure='simplify/tseitin-cnf/nlsat-no-inline',
            zero_accuracy=0, inline_vars=False, solve_eqs_preprocessing=False,
            exact_arithmetic=True, randomized_witnesses=False,
            proof_status='Trusted exact Z3 decision; UNSAT has no independently replayed proof object')
        if outcome == z3.sat:
            mark('checking_exact_model')
            model = solver.model()
            checked = 0
            for assertion in assertions:
                if not z3.is_true(z3.simplify(model.eval(assertion, model_completion=True))):
                    return dict(common, status='unknown', reason='SAT model did not evaluate every submitted assertion to exact True',
                                all_assertions_true_in_model=False, exact_assertions_checked=checked,
                                seconds=time.monotonic()-started)
                checked += 1
            common.update(all_assertions_true_in_model=True, exact_assertions_checked=checked,
                          model_completion_used=True)
            mark('serializing_model')
            common['model'] = {name: legacy._exact_model_value(z3, model.eval(z3.Real(name, ctx=ctx),
                                                  model_completion=True)) for name in names}
        elif outcome == z3.unknown:
            common['reason'] = solver.reason_unknown()
        common['seconds'] = time.monotonic()-started
        return common
    except (ValueError, KeyError, TypeError) as exc:
        return dict(common, status='invalid' if phase in ('validation', 'lifting') else 'unknown',
                    reason=type(exc).__name__+': '+str(exc), phase=phase, seconds=time.monotonic()-started)
    except ImportError as exc:
        return dict(common, status='unavailable', reason=str(exc), seconds=time.monotonic()-started)
    except Exception as exc:
        # Parsing, algebraic model evaluation and serialization can also run
        # out of memory. No interrupted or partial answer becomes a verdict.
        return dict(common, status='unknown', reason=type(exc).__name__+': '+str(exc),
                    phase=phase, seconds=time.monotonic()-started)


def solve_smt2(text, *, logic='QF_NRA', model_names=(), timeout_ms=10000,
               memory_mb=512, hard_wall_seconds=20, lift=True):
    """Bounded isolated call; returns exact SAT/UNSAT or honest UNKNOWN."""
    if not isinstance(text, str) or not text.strip() or logic != 'QF_NRA':
        raise ValueError('A nonempty QF_NRA input is required')
    legacy._positive_integer(timeout_ms, 'timeout_ms')
    legacy._positive_integer(memory_mb, 'memory_mb')
    legacy._positive_integer(hard_wall_seconds, 'hard_wall_seconds')
    if hard_wall_seconds > 3600:
        raise ValueError('Bounded calls allow at most 3600 seconds; supervise longer explicit complete workers separately')
    if type(lift) is not bool:
        raise ValueError('lift must be Boolean')
    names = list(model_names)
    if any(not isinstance(n, str) or not n for n in names) or len(set(names)) != len(names):
        raise ValueError('Distinct nonempty model names required')
    request = dict(text=text, logic=logic, model_names=names, timeout_ms=timeout_ms,
                   memory_mb=memory_mb, mode='bounded', lift=lift)
    child = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), '--worker'],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, cwd=ROOT, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    started = time.monotonic()
    timed_out = False
    try:
        stdout, stderr = child.communicate(json.dumps(request), timeout=hard_wall_seconds)
    except subprocess.TimeoutExpired:
        timed_out = True
        child.kill()
        stdout, stderr = child.communicate()
    events = []
    for line in stdout.splitlines():
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(event, dict):
            events.append(event)
    result = next((event.get('result') for event in reversed(events) if event.get('event') == 'result'), None)
    if timed_out or child.returncode or not isinstance(result, dict):
        result = dict(status='unknown', reason='external hard-wall limit' if timed_out else 'backend process failed or omitted final result',
            input_sha256=_sha(text.encode()), source_hashes=source_hashes(),
            independent_unsat_proof=False, diagnostic=stderr[-2000:])
    result.update(process_seconds=time.monotonic()-started, hard_wall_seconds=hard_wall_seconds,
                  process_exit_code=child.returncode, external_timeout=timed_out,
                  phase_events=[e for e in events if e.get('event') == 'phase'])
    return result


def main():
    if sys.argv[1:] != ['--worker']:
        raise SystemExit('Use solve_smt2 or invoke --worker with a JSON request on stdin')
    def emit(event):
        print(json.dumps(event, allow_nan=False), flush=True)
    try:
        request = json.loads(sys.stdin.read())
        result = _worker(request, emit)
    except Exception as exc:
        result = dict(status='invalid', reason=type(exc).__name__+': '+str(exc))
    emit(dict(event='result', result=result))


if __name__ == '__main__':
    main()
