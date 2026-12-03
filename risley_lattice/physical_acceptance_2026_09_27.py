"""Original-physics acceptance interface; optical numerical paths are unexecuted.

An extension/profile witness is only a proposal. This compiler reconstructs
unclipped canonical physics and all actual source restrictions. Exact rational
transformed candidates denote exact inverse-tangent native parameters, not
rounded angle exports. No caller-provided physical-membership flag is trusted.
"""
from fractions import Fraction as F

from . import exact_prior
from .affine_fiber_profile_2026_09_27 import _digest
from .center_expression_arithmetic_2026_09_27 import (
    ExpressionBuilder, dag_fingerprint, evaluate_dag)
from .center_extension_compiler_2026_09_27 import compile_center_extension
from .output_transmission_margins_2026_09_27 import _fingerprint
from .output_transmission_refinement_2026_09_27 import (
    exit_margins_from_amplitude, SECOND_THRESHOLD)
from .reduced_transfer_graph import build_reduced_transfer_graph, PrismExit

SCHEMA = 'risley.original_physical_acceptance.v1'


def _q(value):
    if isinstance(value, bool) or not isinstance(value, (int, F)):
        raise ValueError('Exact integer or Fraction required')
    return F(value)


def native_coordinate_membership(index, value):
    """Exact scalar prior comparison, reusing existing Sturm-isolated caps.

    This proves a coordinate-domain fact only, never physical existence.
    """
    if type(index) is not int or not 0 <= index < 18:
        raise ValueError('Native coordinate index must be in 0..17')
    value = _q(value)
    prior = exact_prior.transformed_prior()[index]
    if prior.lower.rational is not None:
        return prior.lower.sign*prior.lower.rational <= value <= prior.upper.sign*prior.upper.rational
    cap = prior.upper.cap
    cap.validate()
    r = abs(value)
    if r <= cap.lower:
        return True
    if r >= cap.upper:
        return False
    if exact_prior._evaluate(cap.polynomial, r) == 0:
        return True
    return exact_prior.sturm_root_count(cap.polynomial, cap.lower, r) == 0


def classify_interval_predicates(predicates, intervals):
    """Generic sufficient gate: equalities need exactly [0,0], never overlap.

    Every supported relation compares its actual expression with zero.
    An unproved predicate is unresolved, not evidence of a feasible witness.
    """
    failures = []
    for label, output, relation in predicates:
        lo, hi = map(_q, intervals[output])
        if lo > hi or relation not in ('eq', 'ge', 'gt', 'ne'):
            raise ValueError('Ordered interval and supported relation required')
        proved = (lo == hi == 0 if relation == 'eq' else
                  lo >= 0 if relation == 'ge' else
                  lo > 0 if relation == 'gt' else lo > 0 or hi < 0)
        if not proved:
            failures.append(label)
    return dict(all_predicates_proved=not failures, unresolved_predicates=tuple(failures),
                physical_existence_proved=False)


def classify_exit_root_scope(intervals):
    """Generic distinction between closed and strictly positive exit roots.

    This scalar classification alone proves no optical/source witness.
    """
    pairs = tuple(tuple(map(_q, pair)) for pair in intervals)
    if not pairs or any(len(pair) != 2 or pair[0] > pair[1] for pair in pairs):
        raise ValueError('Nonempty ordered exit-radicand intervals required')
    return dict(all_closed_exit_roots_proved=all(lo >= 0 for lo, hi in pairs),
                all_strict_exit_roots_proved=all(lo > 0 for lo, hi in pairs),
                physical_existence_proved=False)


def compile_physical_acceptance(graph, *, row_keys=None, data_radius=None,
                                profile_threshold=0, strict_transmission=False,
                                max_nodes=500000):
    """Compile original physics and formal record gates without evaluating them.

    Required canonical equalities hold by reconstructed operation semantics.
    Every added equality is a separate exact-zero obligation. Added variables
    receive explicit witness inputs; their existence is never inferred.
    """
    meta = dict(optical_states_evaluated=0, optical_records_instantiated=0,
        optical_expression_evaluations=0, optical_forward_calls=0,
        optical_contractor_visits=0, physical_existence_proved=False)
    try:
        threshold = _q(profile_threshold)
        if threshold < 0 or type(strict_transmission) is not bool:
            raise ValueError('Nonnegative threshold and Boolean strict mode required')
        if type(max_nodes) is not int or max_nodes < 0:
            raise ValueError('Nonnegative node cap required')
        # Reuse the audited source recognition, fixed theorem priors and row map.
        checked = compile_center_extension(graph, row_keys=row_keys,
            data_radius=data_radius, max_nodes=max_nodes)
        if checked['status'] != 'ready':
            raise ValueError('Source recognition: '+checked['reason'])
        source = checked['declaration']
        reference = build_reduced_transfer_graph(graph.n_samples)
        canonical_count = len(reference.variable_names)
        builder = ExpressionBuilder()
        values = {j: builder.input(name) for j, name in enumerate(reference.physical_names)}
        outputs, predicates, branch_bindings = {}, [], []

        def emit(label, expression, relation):
            name = 'accept:'+label
            if name in outputs:
                raise ValueError('Acceptance output label collision')
            outputs[name] = expression
            predicates.append((label, name, relation))
            return name

        def polynomial(poly):
            total = builder.constant(0)
            for monomial, coefficient in sorted(poly.terms.items()):
                term = builder.constant(coefficient)
                for j in monomial:
                    term = term*values[j]
                total = total+term
            return total

        selected = set(source['row_keys'])
        margins = source['required_normalized_root_margins']
        for op in reference.operations:
            if isinstance(op, PrismExit):
                x, B, V, Q = map(polynomial,
                    (op.xin, op.glass_vertical_scaled, op.primary, op.normal_q))
                R2 = Q.square()+V.square()
                L = Q*x+V*B
                radicand = R2-L.square()
                normal = radicand.sqrt()
                u = (Q*L-V*normal)/R2
                t = (V*L+Q*normal)/R2
                values[op.xout], values[op.zout] = u, t
                prefix = reference.variable_names[op.xout][:-2]
                _, axis, sample, prism = prefix.split('_')
                axis, sample, prism = int(axis), int(sample), int(prism)
                radial = emit(prefix+':original_exit_radicand', radicand,
                              'gt' if strict_transmission else 'ge')
                forward = emit(prefix+':original_forward', t, 'gt')
                emit(prefix+':normal_squared_positive', R2, 'gt')
                margin_output = None
                if data_radius is not None and (sample, axis) in selected:
                    margin_output = emit(prefix+':original_data_root_margin',
                        radicand-margins[prism]**2*R2, 'ge')
                Lname, Rname = prefix+':unscaled_raw_tangent', prefix+':normal_squared'
                outputs[Lname], outputs[Rname] = L, R2
                branch_bindings.append(dict(sample=sample, axis=axis, prism=prism,
                    original_radicand=radial, original_forward=forward,
                    original_data_margin=margin_output,
                    unscaled_raw_tangent=Lname, normal_squared=Rname))
                continue
            numerator = polynomial(op.numerator)
            name = reference.variable_names[op.variable]
            if op.kind == 'sqrt':
                emit(name+':original_radicand', numerator, 'ge')
                value = numerator.sqrt()
            elif op.kind == 'ratio':
                denominator = polynomial(op.denominator)
                emit(name+':original_denominator', denominator, 'gt')
                value = numerator/denominator
            elif op.kind == 'value':
                value = numerator
            else:
                raise ValueError('Unsupported canonical operation')
            values[op.variable] = value
        if set(values) != set(range(canonical_count)):
            raise ValueError('Canonical variable reconstruction is incomplete')
        auxiliary_bindings = []
        for j in range(canonical_count, len(graph.variable_names)):
            name = 'source_aux:'+str(j)
            values[j] = builder.input(name)
            auxiliary_bindings.append((j, graph.variable_names[j], name))
        # Tightened bounds and every additional lifted coordinate stay obligations.
        for j, (lo, hi) in enumerate(source['source_cell']):
            emit('source_bound:'+str(j)+':lower', values[j]-lo, 'ge')
            emit('source_bound:'+str(j)+':upper', hi-values[j], 'ge')
        canonical_labels = {c.label for c in reference.equalities}
        additional_equalities = []
        for constraint in graph.equalities:
            if constraint.label in canonical_labels:
                continue
            if constraint.relation != 'eq':
                raise ValueError('An added equality must have relation eq')
            additional_equalities.append(constraint.label)
            emit('source_equality:'+constraint.label, polynomial(constraint.polynomial), 'eq')
        for constraint in graph.inequalities:
            if constraint.relation not in ('ge', 'gt', 'ne'):
                raise ValueError('Unsupported source guard relation')
            emit('source_guard:'+constraint.label, polynomial(constraint.polynomial), constraint.relation)
        row_bindings = []
        for j, (k, axis) in enumerate(source['row_keys']):
            target_name, allowance_name = 'target:'+str(j), 'allowance:'+str(j)
            target, allowance = builder.input(target_name), builder.input(allowance_name)
            Y = values[graph.output_indices[k][axis]]
            name = 'physical_output:'+str(j)
            outputs[name] = Y
            emit('allowance:'+str(j), allowance, 'ge')
            emit('fit:'+str(j)+':lower', allowance+threshold+Y-target, 'ge')
            emit('fit:'+str(j)+':upper', allowance+threshold-Y+target, 'ge')
            row_bindings.append(dict(row_key=(k, axis), actual_output_index=graph.output_indices[k][axis],
                physical_output=name, target_input=target_name, allowance_input=allowance_name))
        dag = builder.freeze(outputs)
        if len(dag.nodes) > max_nodes:
            raise ValueError('node_cap')
        declaration = dict(schema=SCHEMA, source_fingerprint=source['source_fingerprint'],
            source_cell=source['source_cell'], source_variable_names=tuple(graph.variable_names),
            row_keys=source['row_keys'], row_bindings=tuple(row_bindings),
            sample_count=graph.n_samples, rational_sample_step=graph.dt,
            physical_input_names=tuple(reference.physical_names),
            native_prior=exact_prior.export_prior(),
            auxiliary_bindings=tuple(auxiliary_bindings), predicates=tuple(predicates),
            branch_bindings=tuple(branch_bindings), data_radius=source['data_radius'],
            required_normalized_root_margins=margins, profile_threshold=threshold,
            strict_transmission=strict_transmission,
            canonical_equations_proved_by_operation_semantics=tuple(c.label for c in reference.equalities),
            added_equalities_require_exact_zero=tuple(additional_equalities),
            canonical_operations_reconstructed=True, source_diagnostic_operations_trusted=False,
            original_physics_unclipped=True, clipped_diagnostics_used_for_acceptance=False,
            all18_parameters_retained=True, rational_transformed_candidate_required=True,
            optical_records_instantiated=0, physical_existence_proved=False,
            all_declared_rows_selected=len(source['row_keys']) == 2*graph.n_samples,
            dag_fingerprint=dag_fingerprint(dag))
        if _fingerprint(graph) != source['source_fingerprint']:
            raise ValueError('Source changed during acceptance compilation')
        return dict(meta, status='ready', reason=None, dag=dag, declaration=declaration,
            settings=dict(max_nodes=max_nodes), node_count=len(dag.nodes),
            fingerprint=_digest(declaration))
    except (ValueError, TypeError, KeyError, AttributeError, IndexError, ArithmeticError) as error:
        return dict(meta, status='unresolved', reason=str(error), dag=None)


def verify_physical_acceptance_program(graph, program, *, row_keys=None,
        data_radius=None, profile_threshold=0, strict_transmission=False):
    try:
        actual = compile_physical_acceptance(graph, row_keys=row_keys,
            data_radius=data_radius, profile_threshold=profile_threshold,
            strict_transmission=strict_transmission, **program['settings'])
        return actual['status'] == 'ready' and actual == program
    except (ValueError, TypeError, KeyError, AttributeError, IndexError, ArithmeticError):
        return False


def enclose_physical_acceptance(graph, point, targets, allowances=None, *,
        auxiliary_values=None, row_keys=None, data_radius=None, profile_threshold=0,
        strict_transmission=False, program=None, bits=128, max_nodes=500000,
        max_operations=1000000, max_rational_bits=16384):
    """Numerical original-physics witness check; NOT run on optics in this phase.

    All actual point and auxiliary values are exact rationals. Failure or an
    unresolved equality yields no existence claim. A positive result refers
    to exact inverse-tangent native parameters and the exact rational grid.
    """
    try:
        if program is None:
            program = compile_physical_acceptance(graph, row_keys=row_keys,
                data_radius=data_radius, profile_threshold=profile_threshold,
                strict_transmission=strict_transmission, max_nodes=max_nodes)
        if not verify_physical_acceptance_program(graph, program, row_keys=row_keys,
                data_radius=data_radius, profile_threshold=profile_threshold,
                strict_transmission=strict_transmission):
            raise ValueError('Actual acceptance source did not verify')
        d = program['declaration']
        names = d['physical_input_names']
        if not isinstance(point, dict) or set(point) != set(names):
            raise ValueError('All18 named exact transformed point coordinates required')
        physical = {name: _q(point[name]) for name in names}
        if not all(native_coordinate_membership(j, physical[name]) for j, name in enumerate(names)):
            raise ValueError('Candidate fails the original algebraic native prior')
        aux = {} if auxiliary_values is None else auxiliary_values
        if not isinstance(aux, dict) or set(aux) != {name for j, name, input_name in d['auxiliary_bindings']}:
            raise ValueError('Every added source variable needs its own exact witness value')
        aux = {name: _q(value) for name, value in aux.items()}
        y = tuple(map(_q, targets))
        eta = (F(0),)*len(y) if allowances is None else tuple(map(_q, allowances))
        if len(y) != len(d['row_keys']) or len(eta) != len(y) or any(e < 0 for e in eta):
            raise ValueError('Actual targets and nonnegative allowances must match selected rows')
        threshold = _q(profile_threshold)
        required_cap = max(abs(v)+e+threshold for v, e in zip(y, eta))
        if data_radius is not None and required_cap > _q(data_radius):
            raise ValueError('Same target/allowance/threshold output cap is not established')
        inputs = dict(physical)
        inputs.update({input_name: aux[name] for j, name, input_name in d['auxiliary_bindings']})
        for binding, value, error in zip(d['row_bindings'], y, eta):
            inputs[binding['target_input']] = value
            inputs[binding['allowance_input']] = error
        evaluation = evaluate_dag(program['dag'], inputs, bits=bits, max_nodes=max_nodes,
            max_operations=max_operations, max_rational_bits=max_rational_bits)
        if evaluation['status'] != 'ready':
            raise ValueError('Original physics arithmetic: '+evaluation['reason'])
        gate = classify_interval_predicates(d['predicates'], evaluation['output_intervals'])
        if _fingerprint(graph) != d['source_fingerprint']:
            raise ValueError('Source changed during physical acceptance')
        accepted = gate['all_predicates_proved']
        root_scope = classify_exit_root_scope(tuple(
            evaluation['output_intervals'][binding['original_radicand']]
            for binding in d['branch_bindings']))
        strict_witness = accepted and root_scope['all_strict_exit_roots_proved']
        verdict = ('accepted_strict_original_physics' if strict_witness else
                   'accepted_closed_source_witness' if accepted else 'unresolved')
        return dict(status='ready', verdict=verdict,
            program=program, physical_point=physical, auxiliary_values=aux,
            targets=y, allowances=eta, required_compatible_output_cap=required_cap,
            evaluation=evaluation, predicate_gate=gate, exit_root_scope=root_scope,
            closed_source_witness_proved=accepted,
            strict_physical_witness_proved=strict_witness,
            physical_existence_proved=strict_witness, original_source_membership_proved=accepted,
            native_parameter_membership_proved=True,
            closed_source_full_declared_record_fit_proved=accepted and d['all_declared_rows_selected'],
            full_declared_record_fit_proved=strict_witness and d['all_declared_rows_selected'],
            full200_record_fit_proved=strict_witness and d['all_declared_rows_selected'] and d['sample_count'] == 200,
            selected_row_fit_proved=accepted, strict_transmission_proved=strict_witness,
            critical_closure_permitted=not strict_transmission,
            exact_native_parameters='inverse tangent of the exact transformed point; seven identity coordinates',
            rounded_native_angle_vector_certified=False,
            sampling_scope='exact t_k=k/20', measurement_or_storage_error_bound_verified=False,
            unique_recovery_proved=False)
    except (ValueError, TypeError, KeyError, AttributeError, IndexError, ArithmeticError) as error:
        return dict(status='unresolved', reason=str(error), physical_existence_proved=False,
                    closed_source_witness_proved=False, strict_physical_witness_proved=False,
                    original_source_membership_proved=False, full_declared_record_fit_proved=False,
                    full200_record_fit_proved=False, unique_recovery_proved=False)


def verify_physical_acceptance(graph, point, targets, proof, allowances=None, *,
        auxiliary_values=None, row_keys=None, data_radius=None, profile_threshold=0,
        strict_transmission=False, bits=None):
    """Recompute actual source, exact candidate, actual data and full arithmetic."""
    try:
        settings = proof['evaluation']['settings']
        if bits is not None and (type(bits) is not int or settings['bits'] != bits):
            return False
        actual = enclose_physical_acceptance(graph, point, targets, allowances,
            auxiliary_values=auxiliary_values, row_keys=row_keys, data_radius=data_radius,
            profile_threshold=profile_threshold, strict_transmission=strict_transmission,
            program=proof['program'], bits=settings['bits'], max_nodes=settings['max_nodes'],
            max_operations=settings['max_operations'], max_rational_bits=settings['max_rational_bits'])
        return actual['status'] == 'ready' and actual == proof
    except (ValueError, TypeError, KeyError, AttributeError, IndexError, ArithmeticError):
        return False
