"""Read-only source and serialized-DAG audit of the eight-root threshold.

No optical builder, model, sign compiler or solver is imported or called.
The algebraic factorization is reviewed symbolically; saved exact controls are
verified by source hashes, not rerun here.
"""
import ast
import gzip
import hashlib
import json
from math import gcd
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT/'experiments/results/decision_2026_09_16'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def exact_fraction(pair):
    assert isinstance(pair, list) and len(pair) == 2
    assert all(type(value) is int for value in pair)
    assert pair[1] > 0 and gcd(abs(pair[0]), pair[1]) == 1


def main():
    start = time.monotonic()
    report_path = FOLDER/'structured_threshold.json'
    artifact_path = FOLDER/'structured_threshold.polynomial.json.gz'
    checks_path = FOLDER/'structured_threshold_check.json'
    supervisor_path = FOLDER/'structured_threshold.supervisor.json'
    report = json.loads(report_path.read_text(encoding='utf-8'))
    checks = json.loads(checks_path.read_text(encoding='utf-8'))
    supervisor = json.loads(supervisor_path.read_text(encoding='utf-8'))
    packed = artifact_path.read_bytes()
    artifact = json.loads(gzip.decompress(packed))
    assert report['complete'] and checks['passed']
    assert supervisor['exit_code'] == 0 and not supervisor['timed_out']
    assert digest(artifact_path) == report['output_sha256']
    assert len(packed) == report['compressed_bytes']
    assert artifact['source_hashes'] == report['source_hashes']
    verified_hashes = {}
    for source in (report['source_hashes'], checks['source_hashes']):
        for name, expected in source.items():
            actual = digest(ROOT/name)
            assert actual == expected, name
            verified_hashes[name] = actual

    # Bind the manual recurrence review to exact source expressions.
    source_path = ROOT/'risley_lattice/exact_threshold_axis.py'
    tree = ast.parse(source_path.read_text(encoding='utf-8'))
    axis = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'axis_relation')
    assignments = {target.id: node.value for node in ast.walk(axis) if isinstance(node, ast.Assign)
                   for target in node.targets if isinstance(target, ast.Name)}
    expected = {
        'K': 'c.add(c.mul(B,num),c.mul(c.const(3),X,den))',
        'u': 'c.sub(c.mul(G,Q),c.mul(q,V))',
        'vv': 'c.add(c.mul(G,V),c.mul(q,Q))',
        'P': 'c.sub(c.mul(r,K),c.mul(D,vv,den))',
        'Y': 'c.sub(c.mul(q,D,den),c.mul(Q,K))',
        'Ztarget': 'c.sub(c.mul(G,D,den),c.mul(V,K))',
        'norm': 'c.sub(c.mul(c.sq(A),c.add(c.sq(Y),c.sq(Ztarget))),c.mul(H,c.sq(P)))',
        'er': 'c.sub(c.mul(r,H),c.sq(A))',
        'D': 'c.sub(c.mul(Q,B),c.mul(V,X))',
        'terms': 'dict(constant_sign_expression=c.mul(A,u),root_coefficient_expression=P,reduced_norm_expression=norm)',
    }
    for name, expression in expected.items():
        assert ast.dump(assignments[name]) == ast.dump(ast.parse(expression, mode='eval').body), name
    prism_loop = next(node for node in ast.walk(axis) if isinstance(node, ast.For))
    assert ast.unparse(prism_loop.iter) == 'range(3)'
    guarded_exit = next(node for node in prism_loop.body if isinstance(node, ast.If))
    assert ast.unparse(guarded_exit.test) == 'i < 2'
    root_calls = [node for node in ast.walk(axis) if isinstance(node, ast.Call)
                  and isinstance(node.func, ast.Attribute) and node.func.attr == 'root']
    assert len(root_calls) == 3
    assert sum(isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == 'root'
               for node in ast.walk(guarded_exit)) == 1
    assert report['radical_count'] == artifact['radical_count'] == 2*3+2

    arithmetic = {int(key): value for key, value in artifact['arithmetic'].items()}
    signs = {int(key): value for key, value in artifact['signs'].items()}
    expected_variables = [f'{kind}{i}' for i in (1, 2, 3) for kind in ('V', 'W', 'ng')]
    expected_variables += ['d_W', 'gap', 'beam', 'source', 'threshold']
    bits = {name: 1 << i for i, name in enumerate(expected_variables)}
    degree = {}
    dependencies = {}
    actual_variables = set()
    for node in sorted(arithmetic):
        data = arithmetic[node]
        if data[0] == 'const':
            exact_fraction(data[1])
            degree[node], dependencies[node] = 0, 0
        elif data[0] == 'var':
            assert data[1] in bits
            actual_variables.add(data[1])
            degree[node], dependencies[node] = 1, bits[data[1]]
        else:
            assert data[0] in ('sum', 'product'), 'A radical or non-polynomial node survived'
            exact_fraction(data[1])
            mask = 0
            child_degrees = []
            for child, value in data[2]:
                assert type(child) is int and child < node and child in arithmetic
                mask |= dependencies[child]
                if data[0] == 'sum':
                    exact_fraction(value)
                    child_degrees.append(degree[child])
                else:
                    assert type(value) is int and value > 0
                    child_degrees.append(degree[child]*value)
            dependencies[node] = mask
            degree[node] = max([0]+child_degrees) if data[0] == 'sum' else sum(child_degrees)
    assert actual_variables == set(expected_variables)
    sign_dependencies = {}
    atoms = []
    for node in sorted(signs):
        data = signs[node]
        mask = 0
        if data[0] == 'constant':
            assert type(data[1]) is int and data[1] in (-1, 0, 1)
            children = []
        elif data[0] == 'polynomial':
            assert data[1] in arithmetic
            atoms.append(data[1])
            mask = dependencies[data[1]]
            children = []
        elif data[0] == 'nonzero':
            children = [data[1]]
        elif data[0] == 'product':
            assert data[1] in (-1, 1)
            children = data[2]
        else:
            assert data[0] == 'quadratic_sign' and len(data) == 4
            children = data[1:]
        for child in children:
            assert type(child) is int and child < node and child in signs
            mask |= sign_dependencies[child]
        sign_dependencies[node] = mask
    expected_stats = dict(arithmetic_nodes=len(arithmetic), sign_nodes=len(signs),
                          polynomial_atoms=len(atoms), guards=len(artifact['conjunction']),
                          max_polynomial_degree_upper=max(degree[node] for node in atoms),
                          all_polynomial_leaves_root_free=True)
    for key, value in expected_stats.items():
        assert report[key] == artifact['stats'][key] == value, key

    expected_names = [f'ng{i}' for i in (1, 2, 3)]
    expected_names += [f'{i}:{kind}' for i in (1, 2, 3)
                       for kind in ('Q_rad', 'B_rad', 'E_rad', 'forward', 'intersection')]
    expected_names += ['output-denominator', 'threshold-comparison']
    conjunction = artifact['conjunction']
    assert [row[0] for row in conjunction] == expected_names
    retained = []
    constants = []
    physical_forbidden = bits['threshold'] | bits['source'] | bits['gap'] | bits['d_W']
    for name, node, allowed in conjunction:
        assert node in signs and set(allowed) <= {-1, 0, 1}
        if name == 'threshold-comparison':
            assert node == artifact['comparison_sign_node'] and allowed == [-1, 0, 1]
            assert sign_dependencies[node] & bits['threshold']
            assert signs[node][0] == 'quadratic_sign'
        elif name in ('2:E_rad', '3:E_rad'):
            assert allowed == [1] and signs[node][0] != 'constant'
            assert not sign_dependencies[node] & physical_forbidden
            retained.append(name)
        else:
            assert signs[node] == ['constant', 1] and 1 in allowed
            constants.append(name)
    assert artifact['nontrivial_physical_guards'] == retained == ['2:E_rad', '3:E_rad']
    assert len(constants) == 17
    assert artifact['full18_prior_required'] and artifact['prior_specialized']
    assert artifact['eliminated_last_exit_root']
    assert artifact['required_domain'] == dict(glass_lower=[13, 10], glass_upper=[181, 100],
                                               abs_primary_rotor_upper=[1, 3], abs_beam_upper=[1, 2])
    assert artifact['semantics']['quadratic_sign'] == 'b if a=0; a if b=0 or a=b; otherwise a*c'
    assert artifact['field_divisions'] == artifact['quantified_internal_variables'] == 0

    live_s = set()
    live_a = set()
    pending = [row[1] for row in conjunction]
    while pending:
        node = pending.pop()
        if node in live_s:
            continue
        live_s.add(node)
        data = signs[node]
        if data[0] == 'polynomial':
            live_a.add(data[1])
        elif data[0] == 'nonzero':
            pending.append(data[1])
        elif data[0] == 'product':
            pending.extend(data[2])
        elif data[0] == 'quadratic_sign':
            pending.extend(data[1:])
    pending = list(live_a)
    live_a = set()
    while pending:
        node = pending.pop()
        if node in live_a:
            continue
        live_a.add(node)
        data = arithmetic[node]
        if data[0] in ('sum', 'product'):
            pending.extend(child for child, _ in data[2])
    assert live_s == set(signs) and live_a == set(arithmetic)
    assert all(node in arithmetic for node in artifact['radial_nodes'])
    assert checks['scalar_sign_controls'] == 75 and checks['exact_zero_outputs'] == 11
    assert len(checks['free_polynomial_identities']) == 6

    # The earlier control records direct sources only. Record both transitive
    # exact-polynomial helper sources in this audit as additional provenance.
    reviewed_helpers = {name: digest(ROOT/name) for name in
                        ('experiments/exact_optical_identity_check.py', 'risley_lattice/algebraic_graph.py')}
    output = FOLDER/'structured_threshold_audit.json'
    if output.exists():
        raise FileExistsError('Preserve previous independent threshold audit')
    result = dict(passed=True, seconds=time.monotonic()-start, verified_stats=expected_stats,
                  input_hashes={str(path.relative_to(ROOT)).replace('\\', '/'): digest(path)
                                for path in (artifact_path, report_path, checks_path, supervisor_path)},
                  source_hashes=verified_hashes,
                  additional_reviewed_polynomial_helper_hashes=reviewed_helpers,
                  audit_source_hash=digest(Path(__file__).resolve()),
                  source_formula_ast_checks=list(expected),
                  symbolic_derivation_review=dict(
                      last_transfer='C = E*P + A*D*u*L',
                      rotation_identity='P^2 + D^2*u^2*L^2 = r*(Y^2+Ztarget^2)',
                      norm_identity='(A*D*u*L)^2 - (r*H-A^2)*P^2 = r*N',
                      positive_factors='r>0 and D*L>0 on the original prior and sequential retained strict guards',
                      zero_cases_preserved=True,
                      arbitrary_sign_norm_division=False,
                      last_root_domain_guard_retained=True),
                  retained_strict_physical_guards=retained, accepted_literal_physical_guards=len(constants),
                  threshold_guard_requires_caller_restriction=True,
                  all_dependencies_topological_and_reachable=True,
                  optical_builder_calls=0, sign_compiler_calls=0, exact_identity_reruns=0,
                  optical_forward_evaluations=0, inverse_optimizer_calls=0, archive_records_read=0,
                  scope='Independent source/formula review and saved-DAG verification; not full compiler replay or a proof-assistant certificate.')
    output.write_text(json.dumps(result, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
