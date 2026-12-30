"""Actual-source multi-row carrier and final joint-proposal proof binding.

Compilation accepts only formal target symbols. Numerical optical entrypoints
are separate and are intentionally not executed in source-only controls.
"""
from fractions import Fraction as F

from . import center_expression_arithmetic_2026_09_27 as arithmetic
from . import seven_degree_residual_minorant_v13_2026_09_27 as residual
from . import seven_degree_affine_corners_v14_2026_09_27 as affine_source
from . import affine_corner_minorant_v14_2026_09_27 as corners
from . import joint_row_minorant_v15_2026_09_27 as joint
from .output_transmission_margins_2026_09_27 import _fingerprint

SCHEMA='risley.seven_degree_joint_rows.v15'
AFFINE_NAMES=residual.AFFINE_NAMES
WEDGE_NAMES=('A1','A2','A3')
SOURCE_NAMES=('source_x','source_y')


def compile_joint_optical_rows(graph,*,row_keys=None,affine_box=None,max_nodes=650000):
    """Bind every proposed row/corner to actual source, with no chosen weights."""
    out=dict(schema=SCHEMA+'.rows',status='unresolved',reason=None,dag=None,
        optical_records_instantiated=0,optical_states_evaluated=0,
        optical_expression_evaluations=0,optical_derivative_boxes=0,
        optical_forward_calls=0,physical_existence_proved=False)
    try:
        keys=residual.coefficients_source._rows(graph.n_samples,row_keys)
        # Zero weights are only a frozen compiler transport convention. All
        # actual F rows and target SYMBOLS are still constructed and retained.
        carrier=residual.compile_residual_minorant_source(graph,
            row_weights=tuple((key,F(0)) for key in keys),max_nodes=max_nodes)
        if carrier['status']!='ready':raise ValueError('Actual row carrier: '+str(carrier['reason']))
        box=affine_source._affine_box(carrier,affine_box)
        builder=corners._Builder(carrier['dag'],max_nodes)
        original=dict(carrier['dag'].outputs)
        outputs={name:arithmetic.Expr(builder,j) for name,j in carrier['dag'].outputs}
        input_indices={node.value:j for j,node in enumerate(carrier['dag'].nodes) if node.op=='input'}
        rows=[];bindings=[]
        for binding in carrier['declaration']['row_bindings']:
            k,a=binding['row_key'];name=f'joint_residual_row:{k}:{a}'
            if name in outputs:raise ValueError('Reserved actual row output collision')
            value=arithmetic.Expr(builder,original[binding['output_name']])-arithmetic.Expr(builder,input_indices[binding['target_input_name']])
            outputs[name]=value;rows.append(name)
            bindings.append(dict(binding,row_id=f'sample:{k}:axis:{a}',residual_output=name,residual_node=value.index))
        row_dag=builder.freeze(outputs)
        program=joint.compile_multirow_corners(row_dag,row_outputs=tuple(rows),affine_names=AFFINE_NAMES,
            affine_box=box,retained_affine_names=SOURCE_NAMES,max_nodes=max_nodes)
        if program['status']!='ready':raise ValueError('Actual row corners: '+str(program['reason']))
        fingerprint=carrier['declaration']['source_fingerprint']
        physical_bounds=dict(carrier['declaration']['physical_input_bounds']);physical_bounds.update(box)
        d=dict(schema=SCHEMA,source_fingerprint=fingerprint,
            row_keys=keys,row_ids=tuple(b['row_id'] for b in bindings),row_bindings=tuple(bindings),
            row_outputs=tuple(rows),affine_box=box,physical_input_bounds=physical_bounds,
            inner_names=residual.INNER_NAMES,outer_names=residual.OUTER_NAMES,
            affine_names=AFFINE_NAMES,wedge_names=WEDGE_NAMES,source_names=SOURCE_NAMES,
            chart_source_tangent_bounds=carrier['declaration']['chart_source_tangent_bounds'],
            row_dag_fingerprint=arithmetic.dag_fingerprint(row_dag),
            corner_program_fingerprint=program['fingerprint'],
            all18_parameters_retained=True,all16_shared_affine_corners_per_row=True,
            formal_observations_only=True,proposal_weights_not_chosen=True,
            carrier_zero_weights_are_not_a_proposal=True,
            original_unclipped_domains_retained=True,physical_prism_order_unchanged=True,
            source_extra_constraints_remain_restrictions=True,
            native_angular_membership_proved=False,physical_existence_proved=False,
            useful_optical_exclusion_proved=False,full_prior_coverage_proved=False,
            sample_count=graph.n_samples,sample_step=graph.dt)
        if _fingerprint(graph)!=fingerprint:raise ValueError('Source changed during row compilation')
        out.update(status='ready',dag=program['dag'],row_dag=row_dag,carrier=carrier,
            corner_program=program,declaration=d,node_count=program['node_count'],
            settings=dict(max_nodes=max_nodes),fingerprint=corners._digest(d))
    except (ValueError,TypeError,KeyError,AttributeError,IndexError,ArithmeticError) as error:out['reason']=str(error)
    return out


def verify_joint_optical_rows(graph,compiled,*,row_keys=None,affine_box=None):
    try:
        actual=compile_joint_optical_rows(graph,row_keys=row_keys,affine_box=affine_box,**compiled['settings'])
        return actual['status']=='ready' and actual==compiled and corners._digest(actual)==corners._digest(compiled)
    except (ValueError,TypeError,KeyError,AttributeError,IndexError,ArithmeticError):return False


def compile_joint_optical_proposal(graph,compiled,proposal,*,row_keys=None,affine_box=None,
        max_terms=8192,max_source_terms=256,max_polynomial_operations=1500000,max_rational_bits=16384,max_degree=64):
    """Purely symbolic final-weight compilation, still with formal targets."""
    if not verify_joint_optical_rows(graph,compiled,row_keys=row_keys,affine_box=affine_box):
        raise ValueError('Actual multirow source replay failed')
    chosen=joint._proposal(compiled['declaration']['row_ids'],proposal)
    program=joint.compile_weighted_rows(compiled['row_dag'],row_outputs=compiled['declaration']['row_outputs'],
        row_weights=chosen['row_weights'],max_nodes=compiled['settings']['max_nodes'],max_terms=max_terms,
        max_source_terms=max_source_terms,max_polynomial_operations=max_polynomial_operations,
        max_rational_bits=max_rational_bits,max_degree=max_degree)
    if _fingerprint(graph)!=compiled['declaration']['source_fingerprint']:raise ValueError('Source changed during proposal compilation')
    return dict(schema=SCHEMA+'.proposal',status=program['status'],reason=program['reason'],
        actual_source_fingerprint=compiled['declaration']['source_fingerprint'],
        actual_row_context_fingerprint=compiled['fingerprint'],proposal=chosen,weighted_program=program,
        formal_targets_uninstantiated=True,proposal_is_not_a_numerical_proof=True,
        optical_expression_evaluations=0,physical_existence_proved=False)


def certify_joint_optical_proposal(graph,compiled,inputs,targets,allowances,proposal,*,
        row_keys=None,affine_box=None,wedge_anchor,**settings):
    """Numerical optical final gate; compilation or LP success alone proves nothing."""
    if not verify_joint_optical_rows(graph,compiled,row_keys=row_keys,affine_box=affine_box):
        raise ValueError('Actual multirow source/context replay failed')
    d=compiled['declaration'];chosen=joint._proposal(d['row_ids'],proposal)
    box=residual.source_input_box(compiled['carrier'],inputs)
    if any(box[name]!=d['affine_box'][name] for name in AFFINE_NAMES):
        raise ValueError('Actual affine intervals differ from source corner domain')
    data,record=residual._data(d['row_bindings'],targets,allowances)
    full=dict(box);full.update(data)
    if 'max_nodes' in settings and settings['max_nodes']!=compiled['settings']['max_nodes']:
        raise ValueError('Node cap differs from actual compiled source context')
    settings=dict(settings,max_nodes=compiled['settings']['max_nodes'])
    proof=joint.certify_joint_row_proposal(compiled['row_dag'],full,chosen,
        row_ids=d['row_ids'],row_outputs=d['row_outputs'],affine_names=AFFINE_NAMES,
        retained_affine_names=SOURCE_NAMES,wedge_names=WEDGE_NAMES,wedge_anchor=wedge_anchor,**settings)
    if _fingerprint(graph)!=d['source_fingerprint']:raise ValueError('Source changed during final whole-product checking')
    noise=sum((abs(weight)*entry[2] for weight,entry in zip(chosen['row_weights'],record)),F(0))
    minorant=proof['minorant']
    return dict(schema=SCHEMA+'.certificate',status=proof['status'],reason=proof['reason'],
        actual_source_fingerprint=d['source_fingerprint'],actual_row_context_fingerprint=compiled['fingerprint'],
        proposal=chosen,physical_inputs=box,row_data=record,whole_product_proof=proof,
        minorant=minorant,inner_names=residual.INNER_NAMES,outer_names=residual.OUTER_NAMES,
        original_inner_box=tuple(box[name] for name in residual.INNER_NAMES),
        outer_box=tuple(box[name] for name in residual.OUTER_NAMES),
        weighted_noise_allowance=noise,
        selected_row_incompatibility_proved=minorant is not None and minorant['whole_box_lower']>noise,
        raw_full_sup_norm_dominates_signed_combination=True,
        minorant_source_binding_verified=minorant is not None,
        rowwise_proposal_bound_used_as_optical_proof=False,
        full_v12_feedback_premises_verified=False,physical_existence_proved=False,
        native_angular_membership_proved=False,outer_identifiability_proved=False)


def verify_joint_optical_proposal(graph,compiled,inputs,targets,allowances,proposal,certificate,*,
        row_keys=None,affine_box=None,wedge_anchor,bits=None):
    try:
        settings=certificate['whole_product_proof']['settings']
        if bits is not None and (type(bits) is not int or settings['bits']!=bits):return False
        actual=certify_joint_optical_proposal(graph,compiled,inputs,targets,allowances,proposal,
            row_keys=row_keys,affine_box=affine_box,wedge_anchor=wedge_anchor,**settings)
        return actual==certificate and corners._digest(actual)==corners._digest(certificate)
    except (ValueError,TypeError,KeyError,AttributeError,IndexError,ArithmeticError):return False
