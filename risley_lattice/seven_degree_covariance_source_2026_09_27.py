"""Symbolic original-source inputs for the seven-degree covariance test.

No optical observations, values, derivatives or covariance enclosures are
evaluated here. All eighteen physical coordinates remain symbolic inputs.
"""
from fractions import Fraction as F

from .center_expression_arithmetic_2026_09_27 import (
    Expr, _normalize_dag, dag_fingerprint, _digest)
from .seven_degree_coefficients_2026_09_27 import (
    compile_seven_degree_coefficients, _CappedBuilder)
from .center_extension_compiler_2026_09_27 import AFFINE, NATIVE_AFFINE_BOX
from .output_transmission_margins_2026_09_27 import _fingerprint, _q

SCHEMA = 'risley.seven_degree_covariance_source.v1'
AFFINE_NAMES = ('d_W', 'gap', 'source_x', 'source_y')
WEDGE_NAMES = ('a1', 'a2', 'a3')


def _copy_builder(dag, max_nodes):
    dag = _normalize_dag(dag)
    if len(dag.nodes) > max_nodes:
        raise ArithmeticError('node_cap')
    builder = _CappedBuilder(max_nodes)
    builder._nodes = list(dag.nodes)
    builder._intern = {node: j for j, node in enumerate(dag.nodes)}
    builder._inputs = list(dag.input_names)
    return builder


def _symbolic_gradients(builder, original_dag, output_indices, coordinates):
    """Exact forward chain rules on selected ancestors, without evaluation.

    The entire source prefix stays in builder. Zero/one simplification only
    inspects exact literal nodes, never a value of a nonconstant expression.
    The original positive-root branch supplies the derivative domain.
    """
    dag = _normalize_dag(original_dag)
    if len(set(coordinates)) != len(coordinates) or any(x not in dag.input_names for x in coordinates):
        raise ValueError('Distinct actual input derivative coordinates required')
    active = set(output_indices)
    if any(type(j) is not int or not 0 <= j < len(dag.nodes) for j in active):
        raise ValueError('Invalid derivative output node')
    for j in range(len(dag.nodes)-1, -1, -1):
        if j in active:
            active.update(dag.nodes[j].args)
    zero, one = builder.constant(0), builder.constant(1)

    def constant(x):
        node = builder._nodes[x.index]
        return node.value if node.op == 'constant' else None

    def add(x, y):
        a, b = constant(x), constant(y)
        if a == 0:
            return y
        if b == 0:
            return x
        if a is not None and b is not None:
            return builder.constant(a+b)
        return x+y

    def mul(x, y):
        a, b = constant(x), constant(y)
        if a == 0 or b == 0:
            return zero
        if a == 1:
            return y
        if b == 1:
            return x
        if a is not None and b is not None:
            return builder.constant(a*b)
        return x*y

    derivatives = {}
    for j, node in enumerate(dag.nodes):
        if j not in active:
            continue
        value = Expr(builder, j)
        args = tuple(Expr(builder, i) for i in node.args)
        rows = tuple(derivatives[i] for i in node.args)
        if node.op == 'constant':
            result = (zero,)*len(coordinates)
        elif node.op == 'input':
            result = tuple(one if name == node.value else zero for name in coordinates)
        elif node.op == 'add':
            result = tuple(add(a, b) for a, b in zip(*rows))
        elif node.op == 'neg':
            result = tuple(mul(builder.constant(-1), a) for a in rows[0])
        elif node.op == 'mul':
            result = tuple(add(mul(a, args[1]), mul(args[0], b)) for a, b in zip(*rows))
        elif node.op == 'square':
            result = tuple(mul(mul(builder.constant(2), args[0]), a) for a in rows[0])
        elif node.op == 'reciprocal':
            result = tuple(mul(mul(builder.constant(-1), a), value.square()) for a in rows[0])
        elif node.op == 'sqrt':
            result = tuple(zero if constant(a) == 0 else mul(a, (2*value).reciprocal()) for a in rows[0])
        else:
            raise ValueError('Only smooth arithmetic supports symbolic derivatives')
        derivatives[j] = result
    return {j: derivatives[j] for j in output_indices}


def compile_seven_degree_covariance_source(graph, *, axis=0, sample_indices=None,
        wedge_scales=(1, 1, 1), max_nodes=2000000):
    """Compile actual u, S and r for the normalized-source Schur formula.

    v_j=c_j*sin(ax_j), z=source_axis/d_W, S=W_z and W_vj=S*r_j.
    c_j are fixed positive exact constants. Rotor and hardware values remain
    symbolic; derivatives hold them fixed. No covariance positivity follows
    from compiling these expressions.
    """
    meta = dict(optical_records_instantiated=0, optical_states_evaluated=0,
        optical_expression_evaluations=0, optical_derivative_boxes=0,
        optical_forward_calls=0, optical_contractor_visits=0,
        covariance_positive_proved=False, inverse_recovery_proved=False)
    try:
        if type(axis) is not int or axis not in (0, 1):
            raise ValueError('One actual axis required')
        if type(max_nodes) is not int or max_nodes < 0:
            raise ValueError('Nonnegative node cap required')
        fingerprint = _fingerprint(graph)
        samples = tuple(range(graph.n_samples)) if sample_indices is None else tuple(sample_indices)
        if (not samples or len(set(samples)) != len(samples) or
                any(type(k) is not int or not 0 <= k < graph.n_samples for k in samples)):
            raise ValueError('Distinct actual sample indices required')
        scales = tuple(_q(c) for c in wedge_scales)
        if len(scales) != 3 or min(scales) <= 0:
            raise ValueError('Three positive fixed wedge scales required')
        source = compile_seven_degree_coefficients(graph,
            row_keys=tuple((k, axis) for k in samples), max_nodes=max_nodes)
        if source['status'] != 'ready':
            raise ValueError('Original coefficient source: '+str(source['reason']))
        original = source['dag']
        builder = _copy_builder(original, max_nodes)
        outputs = {name: Expr(builder, j) for name, j in original.outputs}
        inputs = {node.value: Expr(builder, j) for j, node in enumerate(original.nodes) if node.op == 'input'}
        affine = tuple(builder.input(name) for name in AFFINE_NAMES)
        d, gap, _, _ = affine
        coefficient_nodes = tuple(dict.fromkeys(index for row in source['declaration']['row_outputs']
            for name in (row[0],)+row[1] for index in (dict(original.outputs)[name],)))
        gradients = _symbolic_gradients(builder, original, coefficient_nodes, WEDGE_NAMES)
        normal_cubes = []
        for name in WEDGE_NAMES:
            square = 1+inputs[name].square()
            normal_cubes.append(square*square.sqrt())
        # Unit rotors are constructed without dividing the canonical a*u by a.
        # Thus zero physical wedges remain regular symbolic inputs.
        rotors = []
        for i in range(3):
            h, phase = inputs[f'h{i+1}'], inputs[f'p{i+1}']
            cstep = (1-h.square())/(1+h.square())
            sstep = 2*h/(1+h.square())
            c, s = (1-phase.square())/(1+phase.square()), 2*phase/(1+phase.square())
            rows = [(c, s)]
            for _ in range(1, graph.n_samples):
                c, s = cstep*c-sstep*s, sstep*c+cstep*s
                rows.append((c, s))
            rotors.append(tuple(rows))
        beam = inputs[('b_x', 'b_y')[axis]]
        incoming = beam/(1+beam.square()).sqrt()
        flat = (6+2*gap)*beam
        for j in range(3):
            flat = flat+3*incoming/(inputs[f'n{j+1}'].square()-incoming.square()).sqrt()
        bindings, sample_outputs = [], []
        for binding in source['declaration']['row_bindings']:
            k = binding['sample']
            coeff = (binding['beta'],)+binding['matrix']
            nodes = tuple(dict(original.outputs)[name] for name in coeff)
            f = outputs[coeff[0]]
            for z, name in zip(affine, coeff[1:]):
                f = f+z*outputs[name]
            gain = outputs[binding['matrix'][2+axis]]
            arg = (f-flat)/d
            weight = gain/(1+arg.square())
            unames, rnames = [], []
            for j in range(3):
                derivative = gradients[nodes[0]][j]
                for z, node in zip(affine, nodes[1:]):
                    derivative = derivative+z*gradients[node][j]
                ratio = derivative*normal_cubes[j]/(d*scales[j]*gain)
                uname, rname = f'cov:u:{k}:{j}', f'cov:r:{k}:{j}'
                outputs[uname], outputs[rname] = rotors[j][k][axis], ratio
                outputs[f'cov:dF_da:{k}:{j}'] = derivative
                unames.append(uname); rnames.append(rname)
            sname, gname = f'cov:S:{k}', f'cov:G:{k}'
            outputs[sname], outputs[gname] = weight, gain
            outputs[f'cov:F:{k}'], outputs[f'cov:atan_argument:{k}'] = f, arg
            sample_outputs.append((tuple(unames), sname, tuple(rnames)))
            bindings.append(dict(sample=k, axis=axis, actual_output_index=binding['actual_output_index'],
                source_coefficient_names=coeff, gain_coefficient=binding['matrix'][2+axis],
                u_outputs=tuple(unames), S_output=sname, r_outputs=tuple(rnames), G_output=gname))
        outputs['cov:Bflat'] = flat
        dag = builder.freeze(outputs)
        declaration = dict(schema=SCHEMA, source_fingerprint=fingerprint,
            coefficient_fingerprint=source['fingerprint'], axis=axis, sample_indices=samples,
            sample_count=len(samples), source_sample_count=graph.n_samples,
            rational_sample_step=graph.dt, wedge_scales=scales,
            wedge_derivative_coordinates='v_j=c_j*a_j/sqrt(1+a_j^2)',
            source_derivative_coordinate='z=source_axis/d_W',
            fixed_during_wedge_derivatives='all outer hardware, rotors and source positions',
            normalized_source_chain_rule_holds_at_fixed_distance=True,
            input_names=dag.input_names,
            input_bounds=source['declaration']['input_bounds']+NATIVE_AFFINE_BOX,
            source_affine_bounds=source['declaration']['source_affine_bounds'],
            affine_indices=AFFINE, all18_inputs_symbolic=True, all4_native_affine_inputs_retained=True,
            source_restrictions_remain_obligations=True, domain_is_restricted_outer_fiber=True,
            domain_outside_seven_degree_intersection_unresolved=True,
            original_prefix_nodes=len(original.nodes), original_prefix_fingerprint=dag_fingerprint(original),
            original_domains_retained=True, original_physics_unclipped=True,
            source_diagonal_gain_positive_analytically=True, numerical_positivity_proved=False,
            zero_wedges_never_divided_out=True, sample_bindings=tuple(bindings),
            sample_outputs=tuple(sample_outputs), dag_fingerprint=dag_fingerprint(dag),
            covariance_positive_proved=False, inverse_recovery_proved=False,
            full_prior_coverage_proved=False, physical_existence_proved=False,
            native_angular_membership_proved=False)
        if _fingerprint(graph) != fingerprint:
            raise ValueError('Source changed during covariance compilation')
        return dict(meta, status='ready', reason=None, source=source, dag=dag,
            declaration=declaration, fingerprint=_digest(declaration), node_count=len(dag.nodes),
            settings=dict(max_nodes=max_nodes))
    except (ValueError, TypeError, KeyError, AttributeError, IndexError, ArithmeticError) as error:
        return dict(meta, status='unresolved', reason=str(error), dag=None)


def verify_seven_degree_covariance_source(graph, compiled, *, axis=0,
        sample_indices=None, wedge_scales=(1, 1, 1)):
    try:
        actual = compile_seven_degree_covariance_source(graph, axis=axis,
            sample_indices=sample_indices, wedge_scales=wedge_scales, **compiled['settings'])
        def digest(item):
            return _digest(dict(item, dag=dag_fingerprint(item['dag']),
                source=dict(item['source'], dag=dag_fingerprint(item['source']['dag']))))
        return actual['status'] == 'ready' and actual == compiled and digest(actual) == digest(compiled)
    except (ValueError, TypeError, KeyError, AttributeError, IndexError, ArithmeticError):
        return False
