"""Export/typecheck full18 inverse questions; never call the optical solver.

The supplied tolerance is a symbolic encoding example, not a changed research
acceptance criterion. Observation values remain free. No solver.check is used.
"""
from fractions import Fraction as F
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT/'experiments/results/decision_2026_09_16'


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT/'risley_lattice'/f'{name}.py')
    module = importlib.util.module_from_spec(spec); sys.modules[name] = module
    spec.loader.exec_module(module); return module


def json_exact(value):
    if isinstance(value, F):
        return [value.numerator, value.denominator]
    raise TypeError(type(value).__name__)


def main():
    FOLDER.mkdir(parents=True, exist_ok=True)
    target = FOLDER/'recovery_queries_check.json'
    if target.exists(): raise FileExistsError('Preserve previous query export')
    source = load('exact_recovery_queries'); backend = load('exact_real_backend')
    start = time.monotonic()
    queries = source.build_queries([1], [F(1, 1000000)]*18)
    z3 = backend._load_z3(); context = z3.Context()
    reports = {}; outputs = {}
    for name, logic in [('feasibility', 'QF_NRA'), ('accuracy', 'NRA')]:
        text = queries[f'{name}_smt2']
        declarations = backend._commands(text, logic)
        assertions = z3.parse_smt2_string(text, ctx=context)
        report = backend._validate_polynomial_formula(z3, assertions, quantified=logic == 'NRA')
        assert all(symbol in declarations for symbol in queries['estimate_names'])
        quantifiers = []; free = set(); pending = list(assertions); seen = set()
        while pending:
            expression = pending.pop()
            if expression.get_id() in seen: continue
            seen.add(expression.get_id())
            if z3.is_quantifier(expression):
                quantifiers.append(expression); pending.append(expression.body()); continue
            if z3.is_var(expression): continue
            if z3.is_app(expression):
                if expression.decl().kind() == z3.Z3_OP_UNINTERPRETED and expression.num_args() == 0:
                    free.add(str(expression.decl().name()))
                pending.extend(expression.children())
        assert not (set(queries['truth_names']) & free)
        if logic == 'NRA':
            assert len(quantifiers) == 1 and quantifiers[0].is_forall()
            assert quantifiers[0].num_vars() == 48
            assert all(name in free for name in queries['estimate_names'])
            report.update(universally_quantified_variables=48, all18_estimate_variables_free=True,
                          no_free_truth_variable_leak=True)
        else:
            assert not quantifiers
        path = FOLDER/f'full18_{name}_symbolic.smt2'; path.write_text(text, encoding='utf-8')
        outputs[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        reports[name] = dict(report, declared_constants=len(declarations), assertions=len(assertions))
    metadata = FOLDER/'recovery_queries.metadata.json'
    metadata.write_text(json.dumps(queries['metadata'], default=json_exact, indent=2)+'\n', encoding='utf-8')
    outputs[metadata.name] = hashlib.sha256(metadata.read_bytes()).hexdigest()
    files = ['risley_lattice/exact_recovery_queries.py','risley_lattice/exact_native_accuracy.py',
             'risley_lattice/exact_smt_graph.py','risley_lattice/exact_real_backend.py',
             'experiments/export_exact_recovery_queries.py']
    report = dict(passed=True, seconds=time.monotonic()-start, z3_version=z3.get_full_version(),
                  parsed_queries=reports, output_hashes=outputs,
                  source_hashes={name: hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in files},
                  all18_physical_unknowns=True, quantifier_scope_checked=True,
                  solver_check_calls=0, optical_forward_evaluations=0, archive_records_read=0,
                  observation_values_supplied=False, inverse_decisions_performed=0,
                  scope='Full optical syntax/type/scope check only; no satisfiability or inverse query was executed')
    target.write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(report), flush=True)


if __name__ == '__main__': main()
