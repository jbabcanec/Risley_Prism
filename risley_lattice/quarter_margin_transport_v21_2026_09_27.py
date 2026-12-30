"""Stronger local fifteen-degree row transport from convex air-ray margins.

Generic costs remain conditional on caller premises. Original-source numerical
APIs are implemented for future use but never executed by the source controls.
"""
from fractions import Fraction as F
from . import row_coupling_v20_2026_09_27 as previous
from . import affine_corner_minorant_v14_2026_09_27 as corners
from .reference_face_terminal_v17_2026_09_27 import _strict_radical_sum

SCHEMA='risley.quarter_margin_transport.v21'
TUBE_WEIGHTS=(F(15,4),F(25,12),F(19,10))
TUBE_RADIUS=F(5,32)
UPPER=(F(93),F(50),F(24))


def coupling_cost(delta_intervals,distance,*,native_fifteen=False,anchor_half=False,endpoints_half=False):
    old=previous.coupling_cost(delta_intervals,distance,native_fifteen=native_fifteen,
        anchor_half=anchor_half,endpoints_half=endpoints_half)
    radius=tuple(max(abs(lo),abs(hi)) for lo,hi in old['delta_intervals'])
    tube=sum((w*r for w,r in zip(TUBE_WEIGHTS,radius)),F(0))
    out={**old,'schema':SCHEMA+'.cost','previous_tube_size':old['tube_size'],'tube_size':tube,
        'tube_weights':TUBE_WEIGHTS,'tube_radius':TUBE_RADIUS,'absolute_response_upper':UPPER}
    if any(radius) and native_fifteen and (anchor_half or endpoints_half) and tube<=TUBE_RADIUS:
        cap=old['distance'][1]*sum((w*r for w,r in zip(UPPER,radius)),F(0))
        out['lower']=-cap if old['lower'] is None else max(old['lower'],-cap)
        out['upper']=cap if old['upper'] is None else min(old['upper'],cap)
        out['methods']=old['methods']+('convex_air_quarter_margin_segment',)
    return out


def flow_certificate(row_keys,values,pair_specs,flows,*,sample_count,axis_rms):
    # Reuse the frozen complete parser, exact row association and divergence.
    # Its old costs are replaced below even when the old tube was unresolved.
    old=previous.flow_certificate(row_keys,values,pair_specs,flows,sample_count=sample_count,axis_rms=axis_rms)
    proofs=[];total=F(0);missing=False
    for i,j,w in old['flows']:
        spec=pair_specs.get((i,j))
        if spec is None:proofs.append(None);missing=True;continue
        cost=coupling_cost(**spec);proofs.append(cost)
        if cost['upper'] is None:missing=True
        else:total+=w*cost['upper']
    out={key:value for key,value in old.items() if key not in ('aggregate_cost','gap','separate_axis_noise_squared')}
    out.update(schema=SCHEMA+'.flow',costs=tuple(proofs),excluded=False,status='unresolved',
        reason='missing_directed_cost' if missing else None)
    if missing:return out
    weights=out['row_weights'];eta=out['axis_rms'];rows=out['row_keys']
    gap=sum((w*y for w,y in zip(weights,out['values'])),F(0))-total
    noise=tuple(sample_count*eta[a]**2*sum((w*w for w,key in zip(weights,rows) if key[1]==a),F(0)) for a in (0,1))
    excluded=_strict_radical_sum(gap,*noise)
    out.update(status='excluded' if excluded else 'unresolved',excluded=excluded,
        reason='strict_separate_axis_RMS_gap' if excluded else 'no_strict_gap',aggregate_cost=total,
        gap=gap,separate_axis_noise_squared=noise)
    return out


def verify_flow_certificate(row_keys,values,pair_specs,flows,certificate,*,sample_count,axis_rms):
    try:
        fresh=flow_certificate(row_keys,values,pair_specs,flows,sample_count=sample_count,axis_rms=axis_rms)
        return fresh==certificate and corners._digest(fresh)==corners._digest(certificate)
    except (ValueError,TypeError,KeyError,IndexError,AttributeError,ArithmeticError):return False


def compile_quarter_source(graph,pairs,*,max_nodes=650000):
    """Authenticate the frozen lag-expression source and bind the new theorem."""
    parent=previous.compile_row_coupling_source(graph,pairs,max_nodes=max_nodes)
    out=dict(schema=SCHEMA+'.source',status='unresolved',reason=parent['reason'],dag=None,parent_program=parent,
        actual_optical_exclusion_proved=False,physical_existence_proved=False,
        optical_expression_evaluations=0,physical_rotor_numerical_evaluations=0,observations_instantiated=0)
    if parent['status']!='ready':return out
    declaration={**parent['declaration'],'tube_weights':TUBE_WEIGHTS,'tube_radius':TUBE_RADIUS,'upper':UPPER,
        'parent_program_fingerprint':parent['fingerprint'],'convex_air_margin_propagation':True,
        'half_anchor_required_for_nonzero_near_comparison':True}
    out.update(status='ready',dag=parent['dag'],declaration=declaration,settings=dict(max_nodes=max_nodes),
        fingerprint=corners._digest(declaration),node_count=parent['node_count'])
    return out


def verify_quarter_source(graph,pairs,compiled):
    try:
        fresh=compile_quarter_source(graph,pairs,**compiled['settings'])
        return fresh['status']=='ready' and fresh==compiled and corners._digest(fresh)==corners._digest(compiled)
    except (ValueError,TypeError,KeyError,IndexError,AttributeError,ArithmeticError):return False


def certify_quarter_source(graph,pairs,compiled,inputs,targets,flows,*,axis_rms,
        bits=128,max_nodes=650000,max_operations=2500000,max_rational_bits=16384):
    """Future numerical source API; never called on optics by these controls."""
    if not verify_quarter_source(graph,pairs,compiled):raise ValueError('Fresh quarter-source replay failed')
    flows=tuple(flows)
    settings=dict(bits=bits,max_nodes=max_nodes,max_operations=max_operations,max_rational_bits=max_rational_bits)
    parent=previous.certify_row_coupling_source(graph,pairs,compiled['parent_program'],inputs,targets,flows,
        axis_rms=axis_rms,**settings)
    out=dict(schema=SCHEMA+'.source_certificate',status='unresolved',excluded=False,reason=parent['reason'],
        program_fingerprint=compiled['fingerprint'],parent_certificate=parent,settings=settings,flow_proof=None,
        physical_existence_proved=False,actual_optical_exclusion_proved=False,full18_recovery_proved=False)
    if parent['cost_specs'] is None:return out
    proof=flow_certificate(parent['row_keys'],parent['values'],dict(parent['cost_specs']),flows,
        sample_count=compiled['declaration']['sample_count'],axis_rms=axis_rms)
    out.update(status=proof['status'],excluded=proof['excluded'],reason=proof['reason'],flow_proof=proof,
        actual_optical_exclusion_proved=proof['excluded'])
    return out


def verify_quarter_certificate(graph,pairs,compiled,inputs,targets,flows,certificate,*,axis_rms):
    try:
        fresh=certify_quarter_source(graph,pairs,compiled,inputs,targets,flows,axis_rms=axis_rms,**certificate['settings'])
        return fresh==certificate and corners._digest(fresh)==corners._digest(certificate)
    except (ValueError,TypeError,KeyError,IndexError,AttributeError,ArithmeticError):return False
