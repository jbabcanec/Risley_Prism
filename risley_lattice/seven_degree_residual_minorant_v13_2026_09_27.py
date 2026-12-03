"""Actual-source, formal-data residual minorants in five physical inner inputs.

Compilation is purely symbolic. Numerical certification is a separate API;
it must never be confused with a compilation result or a physical witness.
"""
from fractions import Fraction as F

from . import center_expression_arithmetic_2026_09_27 as arithmetic
from . import seven_degree_coefficients_2026_09_27 as coefficients_source
from . import partial_inner_minorant_v13_2026_09_27 as partial
from .output_transmission_margins_2026_09_27 import _fingerprint

SCHEMA = 'risley.seven_degree_residual_minorant.v13'
INNER_NAMES = ('A1','A2','A3','source_x','source_y')
AFFINE_NAMES = ('d_W','gap','source_x','source_y')
SINE_CAP = F(31,250)
RESIDUAL_OUTPUT = 'residual:signed_combination'
OUTER_NAMES = ('h1','h2','h3','p1','p2','p3','n1','n2','n3','b_x','b_y','d_W','gap')
NATIVE_ORDER_NAMES = ('h1','h2','h3','A1','A2','A3','p1','p2','p3','n1','n2','n3',
                      'd_W','gap','b_x','b_y','source_x','source_y')


def _plain(value):
    if isinstance(value,arithmetic.ExpressionDAG):
        return {'actual_expression_dag_sha256':arithmetic.dag_fingerprint(value)}
    if isinstance(value,dict):
        if any(type(key) is not str for key in value):
            raise ValueError('String mapping keys required')
        return {key:_plain(item) for key,item in value.items()}
    if isinstance(value,tuple):return tuple(_plain(item) for item in value)
    if isinstance(value,list):return [_plain(item) for item in value]
    return value


def _digest(value):
    return arithmetic._digest(_plain(value))


def _weights(graph,row_weights):
    rows=[]
    for item in row_weights:
        if not isinstance(item,(tuple,list)) or len(item)!=2:
            raise ValueError('Each row weight is ((sample,axis),exact_weight)')
        key,weight=item
        if (not isinstance(key,(tuple,list)) or len(key)!=2 or
            any(type(j) is not int for j in key) or
            not 0<=key[0]<graph.n_samples or key[1] not in (0,1)):
            raise ValueError('Actual sample/axis row key required')
        rows.append((tuple(key),partial._q(weight)))
    if not rows or len({key for key,_ in rows})!=len(rows) or sum(abs(w) for _,w in rows)>1:
        raise ValueError('Distinct nonempty row selection with L1 weight norm at most one required')
    return tuple(rows)


def sine_tangent_leq(sine,tangent):
    """Exact signed squaring test for A/sqrt(1-A^2)<=t; no root evaluation."""
    A,t=partial._q(sine),partial._q(tangent)
    if not -1<A<1:raise ValueError('Sine chart requires |A|<1')
    if A<=0<=t:return True
    if t<0<=A:return False
    left=A*A;right=t*t*(1-A*A)
    return left<=right if A>=0 else left>=right


def compile_residual_minorant_source(graph,*,row_weights,max_nodes=350000):
    """Reconstruct actual selected outputs and a formal signed residual DAG.

    row_weights contain no observations. All selected data remain free formal
    inputs. Every coefficient-source node is translated, including operations
    inactive in the selected residual, so its original value domains persist.
    """
    out=dict(schema=SCHEMA+'.compile',status='unresolved',reason=None,dag=None,
        optical_records_instantiated=0,optical_states_evaluated=0,
        optical_expression_evaluations=0,optical_derivative_boxes=0,
        optical_forward_calls=0,physical_existence_proved=False)
    try:
        if type(max_nodes) is not int or max_nodes<0:raise ValueError('Nonnegative node cap required')
        weights=_weights(graph,row_weights);keys=tuple(key for key,_ in weights)
        source=coefficients_source.compile_seven_degree_coefficients(graph,row_keys=keys,max_nodes=max_nodes)
        if source['status']!='ready':raise ValueError('Coefficient source: '+str(source['reason']))
        fingerprint=source['declaration']['source_fingerprint']
        b=coefficients_source._CappedBuilder(max_nodes)
        mapped=[];chart=[]
        for node in source['dag'].nodes:
            args=tuple(mapped[j] for j in node.args)
            if node.op=='input' and node.value in ('a1','a2','a3'):
                name='A'+node.value[1:];A=b.input(name)
                radicand=1-A.square();root=radicand.sqrt();value=A/root
                chart.append(dict(source_name=node.value,input_name=name,
                    radicand_node=radicand.index,root_node=root.index,tangent_node=value.index))
            elif node.op=='input':value=b.input(node.value)
            elif node.op=='constant':value=b.constant(node.value)
            else:value=b._put(node.op,tuple(arg.index for arg in args),node.value)
            mapped.append(value)
        outputs={name:mapped[j] for name,j in source['dag'].outputs}
        affine=tuple(b.input(name) for name in AFFINE_NAMES)
        total=b.constant(0);bindings=[]
        source_outputs=dict(source['dag'].outputs)
        for (key,weight),binding in zip(weights,source['declaration']['row_bindings']):
            if key!=(binding['sample'],binding['axis']):raise ValueError('Source row ordering mismatch')
            beta=mapped[source_outputs[binding['beta']]]
            matrix=tuple(mapped[source_outputs[name]] for name in binding['matrix'])
            value=beta
            for a,c in zip(affine,matrix):value=value+a*c
            target_name=f'residual:y:{key[0]}:{key[1]}'
            y=b.input(target_name)
            total=total+weight*(value-y)
            output_name=f'residual:F:{key[0]}:{key[1]}'
            outputs[output_name]=value
            bindings.append(dict(row_key=key,weight=weight,actual_output_index=binding['actual_output_index'],
                output_name=output_name,output_node=value.index,target_input_name=target_name,
                beta_name=binding['beta'],matrix_names=binding['matrix']))
        outputs[RESIDUAL_OUTPUT]=total
        dag=b.freeze(outputs)
        declaration=source['declaration']
        physical_bounds={('A'+name[1:] if name in ('a1','a2','a3') else name):
            ((-SINE_CAP,SINE_CAP) if name in ('a1','a2','a3') else bounds)
            for name,bounds in zip(declaration['input_names'],declaration['input_bounds'])}
        physical_bounds.update(dict(zip(AFFINE_NAMES,declaration['source_affine_bounds'])))
        tangent_bounds={item['input_name']:declaration['input_bounds'][declaration['input_names'].index(item['source_name'])] for item in chart}
        if any(not sine_tangent_leq(-SINE_CAP,hi) or not sine_tangent_leq(-SINE_CAP,-lo)
               for lo,hi in tangent_bounds.values()):
            raise ValueError('Empty sine-chart intersection with original source domain')
        d=dict(schema=SCHEMA,source_fingerprint=fingerprint,
            coefficient_dag_fingerprint=arithmetic.dag_fingerprint(source['dag']),
            source_declaration=declaration,dag_fingerprint=arithmetic.dag_fingerprint(dag),
            translated_node_indices=tuple(value.index for value in mapped),
            sine_chart_bindings=tuple(chart),sine_cap=SINE_CAP,
            sine_chart_radicand_lower=1-SINE_CAP*SINE_CAP,
            chart_source_tangent_bounds=tangent_bounds,
            physical_input_bounds=physical_bounds,physical_input_names=tuple(physical_bounds),
            native_order_names=NATIVE_ORDER_NAMES,inner_names=INNER_NAMES,outer_names=OUTER_NAMES,
            row_weights=weights,row_bindings=tuple(bindings),row_keys=keys,
            target_input_names=tuple(item['target_input_name'] for item in bindings),
            weight_l1=sum(abs(weight) for _,weight in weights),residual_output=RESIDUAL_OUTPUT,
            original_source_node_count=len(source['dag'].nodes),
            all_original_nodes_translated=True,all18_parameters_retained=True,
            all13_outer_parameters_retained=True,physical_prism_order_unchanged=True,
            original_physics_unclipped=True,formal_observations_only=True,
            native_angular_membership_proved=False,physical_existence_proved=False,
            full_prior_coverage_proved=False,useful_optical_exclusion_proved=False,
            domain_outside_seven_degree_source_intersection_unresolved=True,
            source_extra_constraints_are_retained_restrictions=True,
            extra_constraints_not_necessary_to_outer_formula=True,
            sample_step=graph.dt,sample_count=graph.n_samples,
            raw_residual_units='workpiece_position',source_position_units='native_workpiece_position',
            wedge_coordinate='A_j=sin(native_wedge_angle_radians)',
            outer_rotor_chart='h_j=tan(pi*dt*N_j); p_j=tan(native_phase_j/2)',
            noise_contract='sum(abs(weight_r)*allowance_r), no noise subtracted from raw minorant')
        if _fingerprint(graph)!=fingerprint:raise ValueError('Source changed during compilation')
        out.update(status='ready',dag=dag,node_count=len(dag.nodes),declaration=d,
            settings=dict(max_nodes=max_nodes),fingerprint=_digest(d))
    except (ValueError,TypeError,KeyError,AttributeError,IndexError,ArithmeticError) as error:
        out['reason']=str(error)
    return out


def verify_residual_minorant_source(graph,compiled,*,row_weights):
    try:
        actual=compile_residual_minorant_source(graph,row_weights=row_weights,**compiled['settings'])
        return actual['status']=='ready' and actual==compiled and _digest(actual)==_digest(compiled)
    except (ValueError,TypeError,KeyError,AttributeError,IndexError,ArithmeticError):return False


def source_input_box(compiled,inputs):
    """Exact original-domain containment including the nonlinear sine chart."""
    d=compiled['declaration'];bounds=d['physical_input_bounds']
    if not isinstance(inputs,dict) or any(type(k) is not str for k in inputs) or set(inputs)!=set(bounds):
        raise ValueError('All eighteen actual named physical inputs required')
    box={name:partial._pair(inputs[name]) for name in bounds}
    for name,(lo,hi) in bounds.items():
        if not lo<=box[name][0]<=box[name][1]<=hi:raise ValueError('Outside source domain: '+name)
    for name,(lo,hi) in d['chart_source_tangent_bounds'].items():
        a,b=box[name]
        if not sine_tangent_leq(-a,-lo) or not sine_tangent_leq(b,hi):
            raise ValueError('Sine interval escapes original tangent source bound: '+name)
    return box


def _data(bindings,targets,allowances):
    keys=tuple(binding['row_key'] for binding in bindings)
    if not isinstance(targets,dict) or not isinstance(allowances,dict) or set(targets)!=set(keys) or set(allowances)!=set(keys):
        raise ValueError('Actual row-key mappings required for targets and allowances')
    # Tuple keys are checked directly, without canonicalizing aliases.
    for mapping in (targets,allowances):
        if any(type(key) is not tuple or len(key)!=2 or any(type(v) is not int for v in key) for key in mapping):
            raise ValueError('Exact (sample,axis) integer tuple keys required')
    values={binding['target_input_name']:partial._q(targets[binding['row_key']]) for binding in bindings}
    eta=tuple(partial._q(allowances[key]) for key in keys)
    if any(value<0 for value in eta):raise ValueError('Nonnegative row allowances required')
    return values,tuple((key,partial._q(targets[key]),e) for key,e in zip(keys,eta))


def certify_residual_minorant(graph,compiled,inputs,targets,allowances,*,
        row_weights,anchor,coefficients=None,**settings):
    """Numerical optical API: fresh source replay plus whole-product remainder.

    This entrypoint is intentionally NOT executed by source-only controls.
    No anchor residual, sign-design or outer-variation premise is inferred.
    """
    if not verify_residual_minorant_source(graph,compiled,row_weights=row_weights):
        raise ValueError('Actual residual source/context replay failed')
    d=compiled['declaration'];fingerprint=d['source_fingerprint']
    box=source_input_box(compiled,inputs)
    data,record=_data(d['row_bindings'],targets,allowances)
    full=dict(box);full.update(data)
    proof=partial.certify_partial_minorant(compiled['dag'],full,output_name=RESIDUAL_OUTPUT,
        inner_names=INNER_NAMES,anchor=anchor,coefficients=coefficients,**settings)
    if _fingerprint(graph)!=fingerprint:raise ValueError('Source changed during numerical certification')
    noise=sum((abs(binding['weight'])*entry[2] for binding,entry in zip(d['row_bindings'],record)),F(0))
    minorant=proof['minorant'] if proof['status']=='ready' else None
    return dict(schema=SCHEMA+'.certificate',status=proof['status'],reason=proof['reason'],
        compiled_fingerprint=compiled['fingerprint'],source_fingerprint=fingerprint,
        physical_inputs=box,row_data=record,row_weights=d['row_weights'],
        inner_names=INNER_NAMES,outer_names=OUTER_NAMES,
        original_inner_box=tuple(box[name] for name in INNER_NAMES),
        outer_box=tuple(box[name] for name in OUTER_NAMES),
        anchor=proof['anchor'],supplied_coefficients=proof['supplied_coefficients'],
        partial_proof=proof,minorant=minorant,weighted_noise_allowance=noise,
        raw_full_record_sup_norm_dominates_signed_combination=True,
        selected_row_incompatibility_proved=(minorant is not None and minorant['whole_box_lower']>noise),
        minorant_source_binding_verified=minorant is not None,
        full_v12_feedback_premises_verified=False,
        physical_existence_proved=False,outer_identifiability_proved=False,
        native_angular_membership_proved=False)


def verify_residual_minorant(graph,compiled,inputs,targets,allowances,certificate,*,
        row_weights,anchor,coefficients=None,bits=None):
    try:
        settings=certificate['partial_proof']['settings']
        if bits is not None and (type(bits) is not int or settings['bits']!=bits):return False
        actual=certify_residual_minorant(graph,compiled,inputs,targets,allowances,
            row_weights=row_weights,anchor=anchor,coefficients=coefficients,**settings)
        return actual==certificate and _digest(actual)==_digest(certificate)
    except (ValueError,TypeError,KeyError,AttributeError,IndexError,ArithmeticError):return False


def bind_feedback_domain(inputs,anchor,context):
    """Check the v12 coordinate/domain association, without proving premises.

    H uses OUTER_NAMES: transformed h/p/beam tangents, native n/d/g. It is
    NOT a Hz/degree box. X uses physical wedge sines and source positions.
    Exact equality with the original X prevents localized-box substitution.
    """
    from .seven_degree_outer_profile_v12_2026_09_27 import _context
    c=_context(context)
    if not isinstance(inputs,dict) or set(inputs)!=set(NATIVE_ORDER_NAMES) or any(type(k) is not str for k in inputs):
        raise ValueError('All eighteen actual physical-chart inputs required')
    box={name:partial._pair(inputs[name]) for name in NATIVE_ORDER_NAMES}
    if not isinstance(anchor,dict) or set(anchor)!=set(INNER_NAMES):
        raise ValueError('Five-coordinate actual inner anchor required')
    point=tuple(partial._q(anchor[name]) for name in INNER_NAMES)
    if c['inner_box']!=tuple(box[name] for name in INNER_NAMES):
        raise ValueError('Context must match the original whole inner box exactly')
    if c['outer_box']!=tuple(box[name] for name in OUTER_NAMES):
        raise ValueError('Context must match all thirteen outer chart intervals exactly')
    if c['anchor_inner']!=point:raise ValueError('Context uses a different inner anchor')
    if c['anchor_distance']!=c['anchor_outer'][OUTER_NAMES.index('d_W')]:
        raise ValueError('Anchor distance differs from actual outer anchor distance')
    return dict(context=c,inner_names=INNER_NAMES,outer_names=OUTER_NAMES,
        inner_box=c['inner_box'],outer_box=c['outer_box'],anchor_inner=point,
        coordinate_units='h/p/beam tangents; native glass/distance/gap; inner sine/position',
        source_binding_verified=False,anchor_residual_verified=False,
        anchor_sign_design_verified=False,outer_variation_verified=False)


def certify_residual_profile_feedback(graph,compiled,inputs,targets,allowances,context,*,
        row_weights,anchor,coefficients=None,**settings):
    """Numerical optical composition; remaining v12 premises stay conditional."""
    from .seven_degree_profile_feedback_v12_2026_09_27 import global_minorant_profile_bound
    certificate=certify_residual_minorant(graph,compiled,inputs,targets,allowances,
        row_weights=row_weights,anchor=anchor,coefficients=coefficients,**settings)
    domain=bind_feedback_domain(certificate['physical_inputs'],certificate['anchor'],context)
    # A uniform eta compatibility claim covers every supplied row allowance.
    # The raw profile bound itself neither subtracts nor double-counts eta.
    if any(eta>domain['context']['allowance'] for _,_,eta in certificate['row_data']):
        raise ValueError('Context uniform allowance is smaller than a supplied row allowance')
    feedback=None
    if certificate['status']=='ready':
        m=certificate['minorant']
        feedback=global_minorant_profile_bound(context,
            tuple(m['coefficients'][name] for name in INNER_NAMES),m['constant'])
    return dict(schema=SCHEMA+'.feedback',status='unresolved' if feedback is None else feedback['status'],
        residual_certificate=certificate,domain_binding=domain,feedback=feedback,
        signed_minorant_source_binding_verified=certificate['minorant_source_binding_verified'],
        full_feedback_premises_verified=False,physical_existence_proved=False,
        unconditional_optical_exclusion_proved=False,outer_identifiability_proved=False)


def verify_residual_profile_feedback(graph,compiled,inputs,targets,allowances,context,certificate,*,
        row_weights,anchor,coefficients=None,bits=None):
    try:
        settings=certificate['residual_certificate']['partial_proof']['settings']
        if bits is not None and (type(bits) is not int or settings['bits']!=bits):return False
        actual=certify_residual_profile_feedback(graph,compiled,inputs,targets,allowances,context,
            row_weights=row_weights,anchor=anchor,coefficients=coefficients,**settings)
        return actual==certificate and _digest(actual)==_digest(certificate)
    except (ValueError,TypeError,KeyError,AttributeError,IndexError,ArithmeticError):return False
