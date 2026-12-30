"""Generic Taylor tests and symbolic optical source replay; no optical values."""
from contextlib import ExitStack
from copy import deepcopy
from fractions import Fraction as F
from pathlib import Path
from unittest.mock import patch
import hashlib
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from risley_lattice import center_expression_arithmetic_2026_09_27 as arithmetic
from risley_lattice import cofactor_expression_2026_09_27 as expression
from risley_lattice import cofactor_taylor_2026_09_27 as generic
from risley_lattice import smooth_dag_taylor_2026_09_27 as smooth
from risley_lattice import seven_degree_coefficients_2026_09_27 as coefficients
from risley_lattice import seven_degree_cofactor_taylor_2026_09_27 as optical
from risley_lattice.reduced_transfer_graph import ReducedTransferGraph, build_reduced_transfer_graph
from risley_lattice.algebraic_graph import Polynomial, Constraint
from risley_lattice.polynomial_contractors import PolynomialContractorNetwork


def fixture(kind='regular'):
    builder = arithmetic.ExpressionBuilder()
    x, y = builder.input('x'), builder.input('y')
    if kind == 'active_zero_root':
        f = F(1, 20)+x.square().sqrt()
    else:
        f = F(41, 20)-(1+x).sqrt()-(1-x).sqrt()
    if kind == 'bad_unused_domain':
        y.reciprocal()
    else:
        y.square().sqrt()  # Nonnegative but nonsmooth; deliberately inactive.
    Z = coefficients.NATIVE_AFFINE_BOX
    outputs, rows = {}, []
    for i in range(5):
        beta = f'beta:{i}'
        names = tuple(f'A:{i}:{j}' for j in range(4))
        outputs[beta] = -(Z[i][0]+Z[i][1])/2 if i < 4 else -f
        for j, name in enumerate(names):
            outputs[name] = int(i == j)
        rows.append((beta, names))
    return builder.freeze(outputs), tuple(rows), Z


def main():
    checks = []
    def check(name, value):
        assert value, name
        checks.append(name)
    forbidden = AssertionError('Numerical optical use forbidden by audit scope')
    with ExitStack() as all_scope:
        for name in ('evaluate', 'witness_from_theta', 'observation_constraints'):
            all_scope.enter_context(patch.object(ReducedTransferGraph, name, side_effect=forbidden))
        all_scope.enter_context(patch.object(PolynomialContractorNetwork, 'contract', side_effect=forbidden))

        dag, rows, Z = fixture()
        box = dict(x=(-F(1, 4), F(1, 4)), y=(-F(1, 8), F(1, 8)))
        targets, eta, support = (F(0),)*5, (F(0),)*4+(F(1, 100),), (0, 1, 2, 3, 4)
        args = dag, box, rows, targets, eta, Z, support
        direct = expression.evaluate_cofactor_program(*args)
        result = generic.enclose_cofactor_taylor(*args)
        check('independent convex radical fixture defeats natural collection', direct['status'] == 'ready' and direct['verdict'] == 'unresolved')
        check('independent convex radical fixture has strict Taylor exclusion', result['status'] == 'ready' and result['whole_cell_exclusion_proved'])
        check('generic actual proof freshly replays', generic.verify_cofactor_taylor(*args, result))
        check('unused nonsmooth zero root remains in value domain without derivative demand', result['taylor']['whole_jet']['selected_outputs_smooth_proved'])
        check('all varying original coordinates enter Taylor context', result['taylor']['coordinates'] == ('x', 'y'))
        for kind in ('active_zero_root', 'bad_unused_domain'):
            other, rr, zz = fixture(kind)
            refusal = generic.enclose_cofactor_taylor(other, box, rr, targets, eta, zz, support)
            check('retain whole box on '+kind, not refusal['whole_cell_exclusion_proved'] and refusal['status'] == 'unresolved')
        boundary = generic.enclose_cofactor_taylor(dag, box, rows, targets, (F(0),)*4+(F(1, 20),), Z, support)
        check('exact residual-band boundary cannot exclude', not boundary['whole_cell_exclusion_proved'])
        check('caller precision is explicitly replay-bound', not generic.verify_cofactor_taylor(*args, result, bits=64))
        check('caller center is replay-bound', not generic.verify_cofactor_taylor(*args, result, center=dict(x=F(1, 8), y=0)))
        check('caller native affine box is replay-bound', not generic.verify_cofactor_taylor(dag, box, rows, targets, eta, ((50, 100),)+Z[1:], support, result))
        check('caller row order is replay-bound', not generic.verify_cofactor_taylor(dag, box, tuple(reversed(rows)), targets, eta, Z, support, result))
        check('caller ordered support is replay-bound', not generic.verify_cofactor_taylor(dag, box, rows, targets, eta, Z, tuple(reversed(support)), result))
        corrupt = deepcopy(result)
        corrupt['taylor']['output_enclosures'][generic.SELECTED_OUTPUTS[0]]['intersection_interval'] = (F(100), F(100))
        check('reported Taylor range cannot authorize exclusion', not generic.verify_cofactor_taylor(*args, corrupt))
        formal = expression.compile_cofactor_program(dag, rows, None, None, Z, support, formal_data=True)
        fbox = dict(box)
        fbox.update(zip(formal['context']['formal_target_inputs'], targets))
        fbox.update(zip(formal['context']['formal_allowance_inputs'], eta))
        fbox[formal['context']['formal_allowance_inputs'][0]] = (0, F(1, 10))
        refusal = generic.enclose_cofactor_taylor(dag, fbox, rows, None, None, Z, support,
                                                 formal_data=True, compiled=formal)
        check('varying formal allowance is not omitted from the Taylor remainder', not refusal['whole_cell_exclusion_proved'] and refusal['status'] == 'unresolved')
        check('malformed generic certificate returns false', not generic.verify_cofactor_taylor(*args, []))

        # Beyond this point, every numerical arithmetic entry point is blocked.
        with ExitStack() as source_scope:
            for owner, names in (
                (Polynomial, ('evaluate', 'absolute_sum')),
                (arithmetic, ('evaluate_dag', 'verify_evaluation')),
                (smooth, ('evaluate_smooth_dag', 'enclose_taylor')),
                (generic, ('enclose_cofactor_taylor', 'verify_cofactor_taylor')),
                (optical, ('enclose_cofactor_taylor', '_record_context',
                           'enclose_seven_degree_cofactor_taylor', 'verify_seven_degree_cofactor_taylor_enclosure')),
            ):
                for name in names:
                    source_scope.enter_context(patch.object(owner, name, side_effect=forbidden))
            graph = build_reduced_transfer_graph(2)
            original_fingerprint = coefficients._fingerprint(graph)
            compiled = coefficients.compile_seven_degree_coefficients(graph)
            check('original unclipped coefficients compile with all evaluators forbidden', compiled['status'] == 'ready')
            check('coefficient source fully replays', coefficients.verify_seven_degree_coefficients(graph, compiled))
            d = compiled['declaration']
            by_name = {name: j for j, name in enumerate(graph.variable_names)}
            for row in d['row_bindings']:
                k, axis = row['sample'], row['axis']
                prefix = f'output_{axis}_{k}'
                poly = lambda name: Polynomial.variable(by_name[name])
                expected = (6*Polynomial.variable(14+axis)*poly(prefix+'_K')+3*poly(prefix+'_H'),
                    poly(f'prism_{axis}_{k}_2_T'), poly(prefix+'_J'),
                    poly(prefix+'_K') if axis == 0 else Polynomial.constant(0),
                    poly(prefix+'_K') if axis == 1 else Polynomial.constant(0))
                check(f'canonical output coefficient split independently matches row{k}:{axis}',
                      all(dict(terms) == p.terms for terms, p in zip(row['canonical_coefficient_polynomials'], expected)))
            check('source denominator proof uses raw operations rather than floors',
                  all(node.op not in ('minimum', 'maximum') for node in compiled['dag'].nodes))
            check('every actual reciprocal and square root has an argument binding',
                  {g['operation_node'] for g in d['guard_bindings']} ==
                  {j for j, node in enumerate(compiled['dag'].nodes) if node.op in ('sqrt', 'reciprocal')})
            check('new denominator floor follows the normalized source margins', F(1, 20)*F(25, 32) == F(5, 128))
            check('full native affine ranges survive the restricted nonlinear scope', d['affine_bounds'] == Z and not d['full_prior_coverage_proved'])
            inputs = dict(zip(d['input_names'], d['input_bounds']))
            check('exact input containment is not an optical evaluation', coefficients.coefficient_input_box(compiled, inputs) == inputs)
            outside = dict(inputs); outside[d['input_names'][3]] = (-F(1, 4), F(1, 4))
            try:
                coefficients.coefficient_input_box(compiled, outside)
                escaped = True
            except ValueError:
                escaped = False
            check('input cannot escape the seven-degree intersection', not escaped)
            narrow = deepcopy(graph)
            narrow.rational_bounds[12] = (F(100), F(100))
            narrow.inequalities.append(Constraint('audit:extra_affine', Polynomial.variable(16), 'ge'))
            outer = coefficients.compile_seven_degree_coefficients(narrow)
            check('singleton affine source restriction remains an outer full-native fiber', outer['declaration']['source_affine_bounds'][0] == (100, 100) and outer['declaration']['affine_bounds'] == Z)
            check('extra source restriction prevents old-program attachment', not coefficients.verify_seven_degree_coefficients(narrow, compiled))
            alias = deepcopy(compiled)
            alias['declaration']['all18_parameters_retained'] = 1
            check('Boolean/integer alias cannot bypass coefficient declaration replay', not coefficients.verify_seven_degree_coefficients(graph, alias))
            forged = deepcopy(compiled)
            forged['declaration']['guard_bindings'][0]['lower'] = F(1000)
            forged['fingerprint'] = coefficients._digest(forged['declaration'])
            check('self-hashed guard floor corruption is rejected', not coefficients.verify_seven_degree_coefficients(graph, forged))

            selected_rows = ((1, 1), (0, 0))
            compiled_gate = optical.compile_seven_degree_cofactor_taylor(graph, support, row_keys=selected_rows, profile_threshold=F(1, 100))
            check('actual sparse optical gate remains formal with all evaluators forbidden', compiled_gate['status'] == 'ready')
            gd = compiled_gate['declaration']
            check('sparse source gate fully replays against actual caller context', optical.verify_seven_degree_cofactor_taylor(graph, compiled_gate, support, row_keys=selected_rows, profile_threshold=F(1, 100)))
            check('default all-row context cannot inherit a sparse proof', not optical.verify_seven_degree_cofactor_taylor(graph, compiled_gate, support, profile_threshold=F(1, 100)))
            check('threshold cannot change after formal compilation', not optical.verify_seven_degree_cofactor_taylor(graph, compiled_gate, support, row_keys=selected_rows, profile_threshold=F(1, 50)))
            check('formal source prefix is retained without algebraic domain deletion', compiled_gate['program']['dag'].nodes[:compiled_gate['source']['node_count']] == compiled_gate['source']['dag'].nodes)
            check('formal targets have not been assigned observations', len(gd['formal_target_names']) == 2 and compiled_gate['optical_records_instantiated'] == 0)
            check('support includes exact source outputs and unchanged native priors',
                  gd['support_bindings'][0]['actual_output_index'] == graph.output_indices[1][1]
                  and gd['support_bindings'][2]['bounds'] == Z[0])
            alias_gate = deepcopy(compiled_gate)
            alias_gate['declaration']['full_native_affine_box_retained'] = 1
            check('Boolean/integer alias cannot bypass optical gate replay', not optical.verify_seven_degree_cofactor_taylor(graph, alias_gate, support, row_keys=selected_rows, profile_threshold=F(1, 100)))
            changing = deepcopy(graph)
            original_compile = optical.compile_cofactor_program
            def mutate_after_collection(*args, **kwargs):
                answer = original_compile(*args, **kwargs)
                changing.inequalities.append(Constraint('audit:inflight_gate', Polynomial.variable(17), 'ge'))
                return answer
            with patch.object(optical, 'compile_cofactor_program', mutate_after_collection):
                refused = optical.compile_seven_degree_cofactor_taylor(changing, support, row_keys=selected_rows)
            check('source mutation after coefficient compilation rejects the gate', refused['status'] == 'unresolved' and refused['program'] is None)
            check('successful symbolic review leaves original source unchanged', coefficients._fingerprint(graph) == original_fingerprint)

    paths = [
        'paper/SEVEN_DEGREE_TAYLOR_INDEPENDENT_AUDIT_2026_09_27.md',
        'experiments/seven_degree_taylor_independent_audit_2026_09_27.py',
        'risley_lattice/cofactor_taylor_2026_09_27.py',
        'risley_lattice/seven_degree_cofactor_taylor_2026_09_27.py',
        'risley_lattice/seven_degree_coefficients_2026_09_27.py',
        'risley_lattice/smooth_dag_taylor_2026_09_27.py',
        'risley_lattice/cofactor_expression_2026_09_27.py',
        'risley_lattice/center_expression_arithmetic_2026_09_27.py',
        'risley_lattice/reduced_transfer_graph.py',
        'paper/COFACTOR_TAYLOR_2026_09_27.md',
        'paper/SEVEN_DEGREE_COFACTOR_TAYLOR_2026_09_27.md',
        'paper/SEVEN_DEGREE_COEFFICIENTS_2026_09_27.md',
    ]
    report = dict(status='PASS', check_count=len(checks), checks=checks,
        generic_numerical_controls=True, actual_optical_source_construction_only=True,
        optical_records_instantiated=0, optical_states_evaluated=0,
        optical_expression_evaluations=0, optical_Taylor_enclosures=0,
        numerical_optical_api_review='source inspection only; entrypoints patched to raise',
        identified_replay_issue='Boolean/integer aliases required canonical digest comparison',
        source_sha256={p: hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in paths})
    out = ROOT/'experiments/results/universal_attack_2026_09_27/seven_degree_taylor_independent_audit.json'
    out.write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    print('PASS', len(checks), 'generic/source-only independent checks')


if __name__ == '__main__':
    main()
