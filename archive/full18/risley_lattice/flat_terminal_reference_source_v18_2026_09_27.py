"""Authenticated symbolic flat-terminal references; no optical numerical API.

The actual candidate retains all eighteen inputs and original restrictions.
Only a reference copy has its terminal wedge tangent replaced by zero.
Every original domain and unresolved reference-operation domain is retained.
"""
from fractions import Fraction as F
from math import isqrt

from . import center_expression_arithmetic_2026_09_27 as arithmetic
from . import center_extension_compiler_2026_09_27 as extension
from . import partial_inner_minorant_v13_2026_09_27 as partial
from . import affine_corner_minorant_v14_2026_09_27 as corners
from .output_transmission_margins_2026_09_27 import _fingerprint

SCHEMA = 'risley.flat_terminal_reference_source.v18'
AFFINE_NAMES = ('d_W', 'gap', 'source_x', 'source_y')
INPUT_NAMES = extension.INPUT_NAMES + AFFINE_NAMES
NATIVE_ORDER_NAMES = ('h1', 'h2', 'h3', 'a1', 'a2', 'a3', 'p1', 'p2', 'p3',
                      'n1', 'n2', 'n3', 'd_W', 'gap', 'b_x', 'b_y', 'source_x', 'source_y')
TERMINAL_ROTOR_NAMES = ('h3', 'p3', 'a3')


class _ExactSubstitutionBuilder(corners._Builder):
    """Only formal constant/zero identities, with all operand domains retained.

    Invalid constant roots/reciprocals remain nodes. No inverse cancellation,
    root sign inference, branch sampling or numerical optical evaluation occurs.
    """
    def _put(self, op, args=(), value=None):
        args = tuple(args)
        constants = tuple(self._nodes[j].value if self._nodes[j].op == 'constant' else None for j in args)
        def literal(v):
            return super(_ExactSubstitutionBuilder, self)._put('constant', value=F(v))
        def existing(j):
            return arithmetic.Expr(self, j)
        if op == 'add':
            if constants[0] == 0:return existing(args[1])
            if constants[1] == 0:return existing(args[0])
            if all(v is not None for v in constants):return literal(constants[0]+constants[1])
        elif op == 'neg' and constants[0] is not None:
            return literal(-constants[0])
        elif op == 'mul':
            if 0 in constants:return literal(0)
            if constants[0] == 1:return existing(args[1])
            if constants[1] == 1:return existing(args[0])
            if all(v is not None for v in constants):return literal(constants[0]*constants[1])
        elif op == 'square' and constants[0] is not None:
            return literal(constants[0]*constants[0])
        elif op == 'reciprocal' and constants[0] is not None and constants[0] != 0:
            return literal(1/constants[0])
        elif op == 'sqrt' and constants[0] is not None and constants[0] >= 0:
            number = constants[0]
            numerator, denominator = isqrt(number.numerator), isqrt(number.denominator)
            if numerator*numerator == number.numerator and denominator*denominator == number.denominator:
                return literal(F(numerator, denominator))
        elif op in ('minimum', 'maximum'):
            if args[0] == args[1]:return existing(args[0])
            if all(v is not None for v in constants):
                return literal((min if op == 'minimum' else max)(constants))
        return super()._put(op, args, value)


def input_ancestors(dag, output_names):
    """Source-structural dependency sets, without evaluating any expression."""
    source = arithmetic._normalize_dag(dag)
    outputs = dict(source.outputs)
    result = {}
    for name in output_names:
        if type(name) is not str or name not in outputs:
            raise ValueError('Actual named output required')
        active, pending = set(), [outputs[name]]
        while pending:
            index = pending.pop()
            if index not in active:
                active.add(index)
                pending.extend(source.nodes[index].args)
        names = {source.nodes[j].value for j in active if source.nodes[j].op == 'input'}
        result[name] = tuple(n for n in source.input_names if n in names)
    return result


def substitute_reference_input(dag, input_name, value=0, *, max_nodes=450000):
    """Generic complete symbolic substitution with original candidate prefix.

    The substitution need not belong to a candidate subcell. Its mathematical
    use must be justified on the reference function's declared global domain.
    This function makes no source/domain-membership or existence assertion.
    """
    source = arithmetic._normalize_dag(dag)
    if type(input_name) is not str or input_name not in source.input_names:
        raise ValueError('Actual reference coordinate required')
    if type(max_nodes) is not int or max_nodes < 0:
        raise ValueError('Nonnegative exact node budget required')
    value = partial._q(value)
    builder = _ExactSubstitutionBuilder(source, max_nodes)
    substituted = builder.constant(value)
    mapped = []
    for index, node in enumerate(source.nodes):
        if node.op == 'input':
            translated = substituted if node.value == input_name else arithmetic.Expr(builder, index)
        elif node.op == 'constant':
            translated = arithmetic.Expr(builder, index)
        else:
            translated = builder._put(node.op, tuple(mapped[j].index for j in node.args), node.value)
        mapped.append(translated)
    outputs = tuple((name, mapped[index]) for name, index in source.outputs)
    reference = builder.freeze(outputs)
    return dict(dag=reference, source_dag_fingerprint=arithmetic.dag_fingerprint(source),
                substituted_input=input_name, substituted_literal=value,
                translated_node_indices=tuple(node.index for node in mapped),
                original_prefix_retained=True, all_source_nodes_translated=True,
                original_node_count=len(source.nodes), node_count=len(reference.nodes),
                reference_membership_in_candidate_cell_required=False,
                physical_existence_proved=False)


def compile_flat_terminal_reference(graph, *, row_keys=None, max_nodes=450000):
    """Compile all18-input flat references from an authenticated actual source.

    No observation is instantiated. The returned formula agrees with the
    original flat terminal reference on every qualifying fifteen-degree row.
    Outside that subset it is the explicitly defined universal extension.
    """
    out = dict(schema=SCHEMA, status='unresolved', reason=None, dag=None,
               optical_records_instantiated=0, optical_states_evaluated=0,
               optical_expression_evaluations=0, optical_derivative_boxes=0,
               optical_forward_calls=0, physical_rotor_evaluations=0,
               physical_existence_proved=False, actual_optical_exclusion_proved=False)
    try:
        if type(max_nodes) is not int or max_nodes < 0:
            raise ValueError('Nonnegative exact node budget required')
        carrier = extension.compile_center_extension(graph, row_keys=row_keys,
            data_radius=None, max_nodes=max_nodes)
        if carrier['status'] != 'ready':
            raise ValueError('Actual source authentication: '+str(carrier['reason']))
        source = carrier['declaration']
        fingerprint = source['source_fingerprint']
        # This copy may use a3=0 even when the actual candidate a3 cell excludes
        # zero. The reference is native in the global theorem box; it need not
        # satisfy candidate-only bounds or extra coupled constraints.
        translated = substitute_reference_input(carrier['dag'], 'a3', 0, max_nodes=max_nodes)
        reference = translated['dag']
        builder = _ExactSubstitutionBuilder(reference, max_nodes)
        affine = tuple(builder.input(name) for name in AFFINE_NAMES)
        outputs = {name: arithmetic.Expr(builder, index) for name, index in reference.outputs}
        reference_outputs = dict(reference.outputs)
        bindings = []
        for row in source['row_bindings']:
            key = (row['sample'], row['axis'])
            beta = arithmetic.Expr(builder, reference_outputs[row['beta']])
            matrix = tuple(arithmetic.Expr(builder, reference_outputs[name]) for name in row['matrix'])
            expression = beta
            for coordinate, coefficient in zip(affine, matrix):
                expression = expression+coordinate*coefficient
            name = f'flat_terminal:F0:{key[0]}:{key[1]}'
            if name in outputs:raise ValueError('Reserved reference output collision')
            outputs[name] = expression
            bindings.append(dict(row_key=key, sample=key[0], axis=key[1],
                actual_output_index=row['actual_output_index'],
                reference_output=name, reference_output_node=expression.index,
                beta_output=row['beta'], matrix_outputs=row['matrix'],
                affine_names=AFFINE_NAMES))
        dag = builder.freeze(outputs)
        if dag.input_names != INPUT_NAMES:
            raise ValueError('All eighteen named coordinates must remain in their declared order')
        selected = tuple(b['reference_output'] for b in bindings)
        coefficient_outputs = tuple(name for b in bindings for name in (b['beta_output'],)+b['matrix_outputs'])
        dependencies = input_ancestors(dag, selected+coefficient_outputs)
        if any(set(names) & set(TERMINAL_ROTOR_NAMES) for names in dependencies.values()):
            raise ValueError('A selected flat reference still depends on terminal rotor hardware')
        if any(set(dependencies[name]) & set(AFFINE_NAMES) for name in coefficient_outputs):
            raise ValueError('A reference coefficient depends on an affine input')
        if any('n3' not in dependencies[name] for name in selected):
            raise ValueError('Terminal glass must remain in every structural reference')
        # Actual association of the zero cross-axis source column is inherited
        # from the carrier and checked here structurally, never by sampling.
        for binding in bindings:
            cross = binding['matrix_outputs'][3 if binding['axis'] == 0 else 2]
            node = dag.nodes[dict(dag.outputs)[cross]]
            if node.op != 'constant' or node.value != 0:
                raise ValueError('Cross-axis source coefficient must be identically zero')
        candidate_bounds = dict(zip(extension.INPUT_NAMES, source['input_bounds']))
        candidate_bounds.update(dict(zip(AFFINE_NAMES, source['source_affine_bounds'])))
        native_bounds = dict(zip(NATIVE_ORDER_NAMES, extension.THEOREM_PRIOR_BOUNDS))
        declaration = dict(schema=SCHEMA, source_fingerprint=fingerprint,
            source_declaration=source, row_keys=source['row_keys'], row_bindings=tuple(bindings),
            reference_outputs=tuple((b['row_key'], b['reference_output']) for b in bindings),
            row_outputs=tuple((b['beta_output'], b['matrix_outputs']) for b in bindings),
            input_names=INPUT_NAMES, native_order_names=NATIVE_ORDER_NAMES,
            candidate_input_bounds=candidate_bounds, physical_input_bounds=candidate_bounds,
            native_outer_input_bounds=native_bounds,
            full_native_affine_box=extension.NATIVE_AFFINE_BOX,
            source_affine_bounds=source['source_affine_bounds'],
            source_original_prior_descriptors=tuple(graph.priors),
            sample_count=graph.n_samples, sample_step=graph.dt,
            carrier_dag_fingerprint=arithmetic.dag_fingerprint(carrier['dag']),
            dag_fingerprint=arithmetic.dag_fingerprint(dag),
            reference_substitution=('a3', F(0)),
            reference_input_dependencies=dependencies,
            terminal_rotor_coordinates_absent_from_reference_ancestors=True,
            terminal_glass_retained=True, common_affine_coordinates=AFFINE_NAMES,
            original_candidate_prefix_retained=True, all_reference_operation_domains_retained=True,
            all18_candidate_inputs_retained=True, physical_prism_order_unchanged=True,
            actual_source_and_row_association_verified=True,
            source_extra_constraints_remain_candidate_obligations=True,
            reference_membership_in_candidate_cell_required=False,
            flattened_reference_is_not_a_candidate_witness=True,
            original_fifteen_degree_membership_verified=False,
            qualifying_output_or_half_margin_premise_verified=False,
            reference_agreement_scope='original flat-terminal response at qualifying native fifteen-degree rows; universal extension elsewhere',
            reference_output_units='original workpiece-position frame',
            speed_chart='h_j=tan(pi*dt*N_j)',
            wedge_chart='a_j=tan(native_wedge_radians)',
            phase_chart='p_j=tan(native_phase_radians/2)',
            beam_chart='b_axis=tan(native_beam_angle_radians)',
            physical_existence_proved=False, actual_optical_exclusion_proved=False,
            useful_whole_cell_confinement_proved=False, full18_recovery_proved=False)
        if _fingerprint(graph) != fingerprint:
            raise ValueError('Source changed during reference compilation')
        out.update(status='ready', carrier=carrier, substitution=translated,
                   dag=dag, node_count=len(dag.nodes), declaration=declaration,
                   settings=dict(max_nodes=max_nodes))
        # Priors are already bound by source reconstruction/fingerprint. Retain
        # their exact content in a simple replay-compatible representation.
        declaration['source_original_prior_descriptors'] = tuple(
            (prior.variable, prior.lower.kind, prior.lower.sign, prior.lower.value,
             prior.upper.kind, prior.upper.sign, prior.upper.value) for prior in graph.priors)
        out['fingerprint'] = corners._digest(declaration)
    except (ValueError, TypeError, KeyError, AttributeError, IndexError, ArithmeticError) as error:
        out['reason'] = str(error)
    return out


def verify_flat_terminal_reference(graph, compiled, *, row_keys=None):
    """Fresh replay of the actual source, internal substitution and row map."""
    try:
        actual = compile_flat_terminal_reference(graph, row_keys=row_keys, **compiled['settings'])
        return (actual['status'] == 'ready' and actual == compiled
                and corners._digest(actual) == corners._digest(compiled))
    except (ValueError, TypeError, KeyError, AttributeError, IndexError, ArithmeticError):
        return False


def candidate_input_box(compiled, inputs):
    """Exact candidate-box containment, with no optical evaluation or witness."""
    declaration = compiled['declaration']
    if not isinstance(inputs, dict) or any(type(name) is not str for name in inputs) or set(inputs) != set(INPUT_NAMES):
        raise ValueError('All eighteen named candidate coordinates required')
    box = {name: partial._pair(inputs[name]) for name in INPUT_NAMES}
    for name, (lo, hi) in declaration['candidate_input_bounds'].items():
        if not lo <= box[name][0] <= box[name][1] <= hi:
            raise ValueError('Candidate leaves original source bound: '+name)
    return box
