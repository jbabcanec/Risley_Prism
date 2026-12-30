"""Source-reconstructed, unclipped affine coefficients on the seven-degree box.

Only symbolic compilation/replay is provided. No observations or optical
values are accepted. Extra source restrictions remain obligations; this
four-affine-coordinate formula is an outer relaxation of that source.
"""
from fractions import Fraction as F

from .algebraic_graph import Polynomial
from .reduced_transfer_graph import ReducedTransferGraph, PrismExit, build_reduced_transfer_graph
from .center_expression_arithmetic_2026_09_27 import ExpressionBuilder, dag_fingerprint, _digest as canonical_digest
from .center_extension_compiler_2026_09_27 import (
    NONLINEAR, AFFINE, INPUT_NAMES, NATIVE_AFFINE_BOX, THEOREM_PRIOR_BOUNDS, _rows)
from .output_transmission_margins_2026_09_27 import _recognized_cell, _fingerprint, _q
from .affine_fiber_profile_2026_09_27 import _digest

SCHEMA = 'risley.seven_degree_coefficients.v1'
DOMAIN_CAPS = tuple(THEOREM_PRIOR_BOUNDS[j] if j not in (3,4,5,14,15)
                    else ((-F(1,8),F(1,8)) if j in (3,4,5) else (-F(15,32),F(15,32)))
                    for j in NONLINEAR)
EXIT_RADICAND_LOWER = F(759,16384)


class _CappedBuilder(ExpressionBuilder):
    def __init__(self, max_nodes):
        super().__init__()
        self.max_nodes = max_nodes

    def _put(self, op, args=(), value=None):
        result = super()._put(op,args,value)
        if len(self._nodes) > self.max_nodes:
            raise ArithmeticError('node_cap')
        return result


def _affine_parts(polynomial):
    """Exact coefficient extraction; no affine value is ever substituted."""
    parts = [{} for _ in range(5)]
    for monomial, coefficient in polynomial.terms.items():
        affine = tuple(j for j in monomial if j in AFFINE)
        other = tuple(j for j in monomial if j not in AFFINE)
        if len(affine) > 1:
            raise ValueError('Canonical output is not affine in the four retained coordinates')
        slot = 0 if not affine else 1+AFFINE.index(affine[0])
        parts[slot][other] = parts[slot].get(other,F(0))+coefficient
    return tuple(Polynomial(part) for part in parts)


def compile_seven_degree_coefficients(graph, *, row_keys=None, max_nodes=250000):
    """Compile actual canonical equations on an explicit restricted q domain.

    The input box is the source's nonlinear box intersected with the proven
    rational seven-degree outer box. An empty intersection returns unresolved.
    No statement is made about the excluded part of the original source box.
    The returned derivative-domain bounds are analytic proof bindings, not
    an interval evaluation or permission to override a generic evaluator.
    """
    meta = dict(optical_records_instantiated=0, optical_states_evaluated=0,
        optical_expression_evaluations=0, optical_forward_calls=0,
        optical_contractor_visits=0, physical_existence_proved=False)
    try:
        if not isinstance(graph,ReducedTransferGraph) or type(graph.n_samples) is not int or not 1<=graph.n_samples<=200:
            raise ValueError('One to200 canonical exact-grid source samples required')
        if type(max_nodes) is not int or max_nodes<0:
            raise ValueError('Nonnegative node cap required')
        fingerprint = _fingerprint(graph)
        cell = _recognized_cell(graph,None)
        if len(graph.priors)!=18 or any(prior.variable!=j or
            prior.lower.kind!='rational' or prior.upper.kind!='rational' or
            prior.lower.sign!=1 or prior.upper.sign!=1 or
            (prior.lower.value,prior.upper.value)!=THEOREM_PRIOR_BOUNDS[j]
            for j,prior in enumerate(graph.priors)):
            raise ValueError('Source priors differ from the proven native outer-domain priors')
        source_q = tuple(cell[j] for j in NONLINEAR)
        domain = tuple((max(lo,a),min(hi,b)) for (lo,hi),(a,b) in zip(source_q,DOMAIN_CAPS))
        if any(lo>hi for lo,hi in domain):
            raise ValueError('empty_seven_degree_intersection')
        rows = _rows(graph.n_samples,row_keys)
        reference = build_reduced_transfer_graph(graph.n_samples)
        canonical_count = len(reference.variable_names)
        output_indices = {reference.output_indices[k][axis]:(k,axis)
                          for k in range(graph.n_samples) for axis in range(2)}
        builder = _CappedBuilder(max_nodes)
        values = {j:builder.input(name) for j,name in zip(NONLINEAR,INPUT_NAMES)}
        outputs, guards, exits, extracted = {}, [], [], {}

        def polynomial(poly):
            result = builder.constant(0)
            for monomial,coefficient in sorted(poly.terms.items()):
                term = builder.constant(coefficient)
                for j in monomial:
                    if j not in values:
                        raise ValueError('Canonical coefficient depends on affine, output or unreconstructed source coordinate')
                    term = term*values[j]
                result = result+term
            return result

        def guard(label, node, argument, lower, strict, theorem):
            name = 'smooth_guard:'+label
            if name in outputs:
                raise ValueError('Guard output collision')
            outputs[name] = argument
            guards.append(dict(label=label, operation_node=node.index,
                argument_node=argument.index, argument_output=name,
                lower=F(lower), strict=strict, theorem=theorem))

        for op in reference.operations:
            if isinstance(op,PrismExit):
                x,B,V,Q = map(polynomial,(op.xin,op.glass_vertical_scaled,op.primary,op.normal_q))
                R2 = Q.square()+V.square()
                tangent = Q*x+V*B
                radicand = R2-tangent.square()
                normal = radicand.sqrt()
                inverse = R2.reciprocal()
                u = (Q*tangent-V*normal)*inverse
                t = (V*tangent+Q*normal)*inverse
                values[op.xout],values[op.zout] = u,t
                prefix = reference.variable_names[op.xout][:-2]
                _,axis,sample,prism = prefix.split('_')
                guard(prefix+':exit_radicand',normal,radicand,EXIT_RADICAND_LOWER,True,'seven_degree_exit_root_and_rotor_norm')
                guard(prefix+':normal_square',inverse,R2,1,False,'unit_rotor_norm')
                forward = 'raw_forward:'+prefix
                outputs[forward] = t
                exits.append(dict(sample=int(sample),axis=int(axis),prism=int(prism),
                    xout=op.xout,zout=op.zout,unscaled_radicand_node=radicand.index,
                    unscaled_radicand_lower=EXIT_RADICAND_LOWER,
                    normalized_root_lower=F(1,5),forward_output=forward,
                    forward_lower=F(1,20),internal_normal_lower=F(25,32)))
                continue
            name = reference.variable_names[op.variable]
            if op.variable in output_indices:
                if op.kind!='value' or op.denominator is not None:
                    raise ValueError('Canonical output is not an exact affine polynomial')
                parts = _affine_parts(op.numerator)
                # Reconstruct the source polynomial before compiling coefficients.
                reconstructed = parts[0]
                for j,part in zip(AFFINE,parts[1:]):
                    reconstructed = reconstructed+part*Polynomial.variable(j)
                if reconstructed.terms!=op.numerator.terms:
                    raise ValueError('Affine extraction did not reconstruct canonical output')
                extracted[output_indices[op.variable]] = (tuple(polynomial(part) for part in parts),
                    tuple(tuple(sorted(part.terms.items())) for part in parts))
                continue
            numerator = polynomial(op.numerator)
            if op.kind=='sqrt':
                value = numerator.sqrt()
                if name.startswith('beam_norm_') or name.endswith('_Q'):
                    floor,strict,theorem = F(1),False,'one_plus_square'
                elif name.endswith('_B'):
                    floor,strict,theorem = F(1),True,'seven_degree_incoming_sine_and_native_glass'
                else:
                    raise ValueError('Unrecognized canonical square-root domain')
                guard(name+':radicand',value,numerator,floor,strict,theorem)
            elif op.kind=='ratio':
                denominator = polynomial(op.denominator)
                inverse = denominator.reciprocal()
                value = numerator*inverse
                if name.startswith(('cstep_','sstep_','U_','W_')):
                    floor,strict,theorem = F(1),False,'one_plus_square'
                elif name.startswith('beam_X_'):
                    floor,strict,theorem = F(1),False,'beam_norm'
                elif name.endswith(('_A','_Bg')):
                    floor,strict,theorem = F(5,128),True,'seven_degree_forward_times_internal_normal'
                elif name.endswith('_T'):
                    floor,strict,theorem = F(1,20),True,'seven_degree_forward'
                else:
                    raise ValueError('Unrecognized canonical reciprocal domain')
                guard(name+':denominator',inverse,denominator,floor,strict,theorem)
            elif op.kind=='value':
                value = numerator
            else:
                raise ValueError('Unsupported canonical operation')
            values[op.variable] = value
        expected = set(range(canonical_count))-set(AFFINE)-set(output_indices)
        if set(values)!=expected or set(extracted)!=set(output_indices.values()):
            raise ValueError('Canonical nonlinear reconstruction is incomplete')
        bindings = []
        for k,axis in rows:
            coefficients,source_parts = extracted[(k,axis)]
            beta = f'beta_{k}_{axis}'
            matrix = tuple(f'A_{k}_{axis}_{j}' for j in range(4))
            for name,value in zip((beta,)+matrix,coefficients):
                outputs[name] = value
            bindings.append(dict(row_id=f'sample:{k}:axis:{axis}',sample=k,axis=axis,
                actual_output_index=graph.output_indices[k][axis],beta=beta,matrix=matrix,
                canonical_coefficient_polynomials=source_parts))
        dag = builder.freeze(outputs)
        if any(node.op in ('minimum','maximum') for node in dag.nodes):
            raise ValueError('Unexpected clipping in original coefficient program')
        guarded = {binding['operation_node'] for binding in guards}
        if guarded!={j for j,node in enumerate(dag.nodes) if node.op in ('sqrt','reciprocal')}:
            raise ValueError('Every nonlinear domain operation must have a source proof binding')
        declaration = dict(schema=SCHEMA,source_fingerprint=fingerprint,source_cell=cell,
            source_variable_names=tuple(graph.variable_names),row_keys=rows,row_bindings=tuple(bindings),
            row_outputs=tuple((r['beta'],r['matrix']) for r in bindings),
            input_names=INPUT_NAMES,input_bounds=domain,source_nonlinear_bounds=source_q,
            proven_rational_domain_caps=DOMAIN_CAPS,nonlinear_indices=NONLINEAR,affine_indices=AFFINE,
            affine_bounds=NATIVE_AFFINE_BOX,source_affine_bounds=tuple(cell[j] for j in AFFINE),
            all18_parameters_retained=True,full_native_affine_box_retained=True,
            domain_is_source_intersection=True,uncovered_source_domain_retained_by_caller=True,
            sample_count=graph.n_samples,rational_sample_step=graph.dt,
            canonical_variable_bindings=tuple((j,values[j].index) for j in sorted(values)),
            canonical_output_affine_reconstruction_verified=True,
            canonical_operations_reconstructed=True,source_diagnostic_operations_trusted=False,
            guard_bindings=tuple(guards),exit_bindings=tuple(exits),
            original_physics_unclipped=True,all_guard_arguments_analytically_positive=True,
            natural_interval_success_proved=False,
            source_extra_constraints_not_certified_by_formula_upper=True,
            physical_existence_proved=False,native_angular_membership_proved=False,
            full_prior_coverage_proved=False,inverse_recovery_proved=False,
            agreement_scope='actual canonical coefficients on restricted rational seven-degree source intersection; extra source constraints remain obligations',
            dag_fingerprint=dag_fingerprint(dag))
        if _fingerprint(graph)!=fingerprint:
            raise ValueError('Source changed during symbolic compilation')
        return dict(meta,status='ready',reason=None,dag=dag,node_count=len(dag.nodes),
            declaration=declaration,fingerprint=_digest(declaration),settings=dict(max_nodes=max_nodes))
    except (ValueError,TypeError,KeyError,AttributeError,IndexError,ArithmeticError) as error:
        return dict(meta,status='unresolved',reason=str(error),dag=None)


def verify_seven_degree_coefficients(graph,compiled,*,row_keys=None):
    """Freshly reconstruct the actual source, restricted domain and whole DAG."""
    try:
        actual = compile_seven_degree_coefficients(graph,row_keys=row_keys,**compiled['settings'])
        return (actual['status']=='ready' and compiled==actual and
                canonical_digest(dict(compiled,dag=dag_fingerprint(compiled['dag'])))==
                canonical_digest(dict(actual,dag=dag_fingerprint(actual['dag']))))
    except (ValueError,TypeError,KeyError,AttributeError,IndexError,ArithmeticError):
        return False


def coefficient_input_box(compiled, inputs):
    """Exact input containment only; not source replay or numerical evaluation."""
    if not isinstance(inputs,dict) or set(inputs)!=set(INPUT_NAMES):
        raise ValueError('All fourteen named exact rational input intervals required')
    result = {}
    for name,(lo,hi) in zip(INPUT_NAMES,compiled['declaration']['input_bounds']):
        value = inputs[name]
        pair = tuple(_q(x) for x in value) if isinstance(value,(list,tuple)) else (_q(value),_q(value))
        if len(pair)!=2 or not lo<=pair[0]<=pair[1]<=hi:
            raise ValueError('Input outside source-restricted seven-degree domain: '+name)
        result[name] = pair
    return result
