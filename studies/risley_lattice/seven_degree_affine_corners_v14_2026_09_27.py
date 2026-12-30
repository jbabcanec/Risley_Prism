"""Formal-data actual-source wrapper for the exact sixteen-corner reduction."""
from fractions import Fraction as F

from . import seven_degree_residual_minorant_v13_2026_09_27 as residual
from . import affine_corner_minorant_v14_2026_09_27 as corners
from . import partial_inner_minorant_v13_2026_09_27 as partial
from .output_transmission_margins_2026_09_27 import _fingerprint

SCHEMA='risley.seven_degree_affine_corners.v14'
WEDGE_NAMES=('A1','A2','A3')
SOURCE_NAMES=('source_x','source_y')
AFFINE_NAMES=residual.AFFINE_NAMES


def _affine_box(source,supplied):
    native=source['declaration']['physical_input_bounds']
    if supplied is None:return {name:native[name] for name in AFFINE_NAMES}
    if not isinstance(supplied,dict) or set(supplied)!=set(AFFINE_NAMES) or any(type(k) is not str for k in supplied):
        raise ValueError('Four actual affine input intervals required')
    result={name:partial._pair(supplied[name]) for name in AFFINE_NAMES}
    if any(not native[name][0]<=pair[0]<=pair[1]<=native[name][1] for name,pair in result.items()):
        raise ValueError('Affine corner box escapes original source domain')
    return result


def compile_seven_degree_affine_corners(graph,*,row_weights,affine_box=None,max_nodes=450000):
    """Compile actual output combinations with formal, uninstantiated targets."""
    out=dict(schema=SCHEMA+'.compile',status='unresolved',reason=None,dag=None,
        optical_records_instantiated=0,optical_states_evaluated=0,
        optical_expression_evaluations=0,optical_derivative_boxes=0,
        optical_forward_calls=0,physical_existence_proved=False)
    try:
        source=residual.compile_residual_minorant_source(graph,row_weights=row_weights,max_nodes=max_nodes)
        if source['status']!='ready':raise ValueError('Residual source: '+str(source['reason']))
        box=_affine_box(source,affine_box)
        program=corners.compile_affine_corner_program(source['dag'],output_name=residual.RESIDUAL_OUTPUT,
            affine_names=AFFINE_NAMES,affine_box=box,retained_affine_names=SOURCE_NAMES,max_nodes=max_nodes)
        if program['status']!='ready':raise ValueError('Affine extraction: '+str(program['reason']))
        fingerprint=source['declaration']['source_fingerprint']
        bounds=dict(source['declaration']['physical_input_bounds']);bounds.update(box)
        d=dict(schema=SCHEMA,source_fingerprint=fingerprint,
            residual_source_fingerprint=source['fingerprint'],corner_program_fingerprint=program['fingerprint'],
            physical_input_bounds=bounds,affine_box=box,affine_names=AFFINE_NAMES,
            wedge_names=WEDGE_NAMES,retained_source_names=SOURCE_NAMES,
            inner_names=residual.INNER_NAMES,outer_names=residual.OUTER_NAMES,
            native_order_names=residual.NATIVE_ORDER_NAMES,
            chart_source_tangent_bounds=source['declaration']['chart_source_tangent_bounds'],
            row_weights=source['declaration']['row_weights'],row_bindings=source['declaration']['row_bindings'],
            target_input_names=source['declaration']['target_input_names'],
            corner_bindings=program['declaration']['corner_bindings'],
            all16_corners_complete=True,all18_parameters_retained=True,
            corner_reduction_covers_whole_affine_box=True,
            original_unclipped_source_prefix_retained=True,
            extra_source_constraints_remain_restrictions=True,
            native_angular_membership_proved=False,physical_existence_proved=False,
            useful_optical_exclusion_proved=False,full_prior_coverage_proved=False,
            formal_observations_only=True,source_slopes_do_not_change_corner_jets=True,
            common_wedge_and_source_slopes_required=True,
            sample_count=graph.n_samples,sample_step=graph.dt)
        if _fingerprint(graph)!=fingerprint:raise ValueError('Source changed during symbolic compilation')
        out.update(status='ready',dag=program['dag'],node_count=program['node_count'],
            residual_source=source,corner_program=program,declaration=d,
            settings=dict(max_nodes=max_nodes),fingerprint=corners._digest(d))
    except (ValueError,TypeError,KeyError,AttributeError,IndexError,ArithmeticError) as error:
        out['reason']=str(error)
    return out


def verify_seven_degree_affine_corners(graph,compiled,*,row_weights,affine_box=None):
    try:
        actual=compile_seven_degree_affine_corners(graph,row_weights=row_weights,affine_box=affine_box,**compiled['settings'])
        return actual['status']=='ready' and actual==compiled and corners._digest(actual)==corners._digest(compiled)
    except (ValueError,TypeError,KeyError,AttributeError,IndexError,ArithmeticError):return False


def certify_seven_degree_corner_minorant(graph,compiled,inputs,targets,allowances,*,
        row_weights,affine_box=None,wedge_anchor,wedge_slopes,source_slopes,**settings):
    """Numerical optical API; source-only controls must not call this function."""
    if not verify_seven_degree_affine_corners(graph,compiled,row_weights=row_weights,affine_box=affine_box):
        raise ValueError('Actual corner source/context replay failed')
    source=compiled['residual_source'];d=compiled['declaration']
    box=residual.source_input_box(source,inputs)
    if any(box[name]!=d['affine_box'][name] for name in AFFINE_NAMES):
        raise ValueError('Numerical affine box differs from all16 declared corners')
    data,record=residual._data(d['row_bindings'],targets,allowances)
    full=dict(box);full.update(data)
    if 'max_nodes' in settings and settings['max_nodes']!=compiled['settings']['max_nodes']:
        raise ValueError('Node cap differs from compiled corner context')
    settings=dict(settings,max_nodes=compiled['settings']['max_nodes'])
    proof=corners.certify_affine_corner_minorant(source['dag'],full,output_name=residual.RESIDUAL_OUTPUT,
        affine_names=AFFINE_NAMES,retained_affine_names=SOURCE_NAMES,inner_names=WEDGE_NAMES,
        anchor=wedge_anchor,wedge_slopes=wedge_slopes,source_slopes=source_slopes,**settings)
    if proof['program']!=compiled['corner_program'] or corners._digest(proof['program'])!=corners._digest(compiled['corner_program']):
        raise ValueError('Actual numerical corner program differs from symbolic source')
    if _fingerprint(graph)!=d['source_fingerprint']:raise ValueError('Source changed during numerical certification')
    combination=proof['combination'] if proof['status']=='ready' else None
    minorant=None
    if combination is not None:
        slopes=dict(combination['wedge_slopes']);slopes.update(combination['source_slopes'])
        constant=combination['constant']
        lower=constant+sum(min(slopes[name]*box[name][0],slopes[name]*box[name][1]) for name in residual.INNER_NAMES)
        minorant=dict(constant=constant,coefficients=slopes,whole_box_lower=lower)
    noise=sum((abs(binding['weight'])*item[2] for binding,item in zip(d['row_bindings'],record)),F(0))
    return dict(schema=SCHEMA+'.certificate',status=proof['status'],reason=proof['reason'],
        compiled_fingerprint=compiled['fingerprint'],source_fingerprint=d['source_fingerprint'],
        physical_inputs=box,row_data=record,row_weights=d['row_weights'],
        inner_names=residual.INNER_NAMES,outer_names=residual.OUTER_NAMES,
        original_inner_box=tuple(box[name] for name in residual.INNER_NAMES),
        outer_box=tuple(box[name] for name in residual.OUTER_NAMES),
        wedge_anchor=proof['anchor'],corner_proof=proof,minorant=minorant,
        weighted_noise_allowance=noise,raw_full_sup_norm_dominates_signed_combination=True,
        minorant_source_binding_verified=minorant is not None,
        selected_row_incompatibility_proved=minorant is not None and minorant['whole_box_lower']>noise,
        full_v12_feedback_premises_verified=False,physical_existence_proved=False,
        outer_identifiability_proved=False,native_angular_membership_proved=False)


def verify_seven_degree_corner_minorant(graph,compiled,inputs,targets,allowances,certificate,*,
        row_weights,affine_box=None,wedge_anchor,wedge_slopes,source_slopes,bits=None):
    try:
        settings=certificate['corner_proof']['settings']
        if bits is not None and (type(bits) is not int or settings['bits']!=bits):return False
        actual=certify_seven_degree_corner_minorant(graph,compiled,inputs,targets,allowances,
            row_weights=row_weights,affine_box=affine_box,wedge_anchor=wedge_anchor,
            wedge_slopes=wedge_slopes,source_slopes=source_slopes,**settings)
        return actual==certificate and corners._digest(actual)==corners._digest(certificate)
    except (ValueError,TypeError,KeyError,AttributeError,IndexError,ArithmeticError):return False
