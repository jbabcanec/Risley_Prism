"""Global pair costs on the native fifteen-degree half-margin domain.

No numerical original-model API is executed by the v22 controls. Generic
premises are explicit caller obligations; symbolic compilation is separate.
"""
from fractions import Fraction as F
from . import quarter_margin_transport_v21_2026_09_27 as previous
from . import affine_corner_minorant_v14_2026_09_27 as corners
from .reference_face_terminal_v17_2026_09_27 import _strict_radical_sum
from .partial_generator_catalog_v14_2026_09_27 import _q
from . import center_expression_arithmetic_2026_09_27 as arithmetic
from . import flat_terminal_reference_source_v18_2026_09_27 as flat
from . import shared_flat_baseline_v18_2026_09_27 as baseline
from . import phase_free_graph_energy_v22_2026_09_27 as graph_energy

SCHEMA='risley.global_half_row_transport.v22'
HALF_RESPONSE_UPPER=(F(18),F(11),F(6))
GLOBAL_PAIR_UPPER=(F(57,2),F(18),F(6))
CLIP_COUPLING=F(1525,1308)


def global_pair_cost(delta_intervals,distance,*,native_fifteen=False,anchor_half=False,endpoints_half=False):
    old=previous.coupling_cost(delta_intervals,distance,native_fifteen=native_fifteen,
        anchor_half=anchor_half,endpoints_half=endpoints_half)
    out={**old,'schema':SCHEMA+'.cost','half_response_upper':HALF_RESPONSE_UPPER,
        'global_pair_upper':GLOBAL_PAIR_UPPER,'clip_coupling':CLIP_COUPLING}
    if native_fifteen and endpoints_half:
        r=tuple(max(abs(lo),abs(hi)) for lo,hi in old['delta_intervals'])
        cap=old['distance'][1]*(18*r[0]+11*r[1]+6*max(r[2],CLIP_COUPLING*(F(3,2)*r[0]+r[1])))
        out.update(lower=-cap if old['lower'] is None else max(old['lower'],-cap),
            upper=cap if old['upper'] is None else min(old['upper'],cap),
            methods=old['methods']+('global_half_margin_clipped_path',),global_path_cap=cap,
            global_path_does_not_require_small_tube=True)
    return out


def flow_certificate(row_keys,values,pair_specs,flows,*,sample_count,axis_rms):
    old=previous.flow_certificate(row_keys,values,pair_specs,flows,sample_count=sample_count,axis_rms=axis_rms)
    proofs=[];total=F(0);missing=False
    for i,j,w in old['flows']:
        spec=pair_specs.get((i,j))
        if spec is None:proofs.append(None);missing=True;continue
        cost=global_pair_cost(**spec);proofs.append(cost)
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


def compile_global_half_source(graph,pairs,*,max_nodes=650000):
    parent=previous.compile_quarter_source(graph,pairs,max_nodes=max_nodes)
    out=dict(schema=SCHEMA+'.source',status='unresolved',reason=parent['reason'],dag=None,parent_program=parent,
        actual_optical_exclusion_proved=False,physical_existence_proved=False,
        optical_expression_evaluations=0,physical_rotor_numerical_evaluations=0,observations_instantiated=0)
    if parent['status']!='ready':return out
    declaration={**parent['declaration'],'parent_program_fingerprint':parent['fingerprint'],
        'half_response_upper':HALF_RESPONSE_UPPER,'global_pair_upper':GLOBAL_PAIR_UPPER,'clip_coupling':CLIP_COUPLING,
        'both_half_endpoints_required_for_global_bound':True,'global_bound_requires_small_tube':False,
        'straight_segment_admissibility_asserted':False}
    out.update(status='ready',dag=parent['dag'],declaration=declaration,settings=dict(max_nodes=max_nodes),
        fingerprint=corners._digest(declaration),node_count=parent['node_count'])
    return out


def verify_global_half_source(graph,pairs,compiled):
    try:
        fresh=compile_global_half_source(graph,pairs,**compiled['settings'])
        return fresh['status']=='ready' and fresh==compiled and corners._digest(fresh)==corners._digest(compiled)
    except (ValueError,TypeError,KeyError,IndexError,AttributeError,ArithmeticError):return False


def certify_global_half_source(graph,pairs,compiled,inputs,targets,flows,*,axis_rms,
        bits=128,max_nodes=650000,max_operations=2500000,max_rational_bits=16384):
    """Future original-source numerical API, never executed in these controls."""
    if not verify_global_half_source(graph,pairs,compiled):raise ValueError('Fresh global-half source replay failed')
    flows=tuple(flows)
    settings=dict(bits=bits,max_nodes=max_nodes,max_operations=max_operations,max_rational_bits=max_rational_bits)
    parent=previous.certify_quarter_source(graph,pairs,compiled['parent_program'],inputs,targets,flows,
        axis_rms=axis_rms,**settings)
    base=parent['parent_certificate']
    out=dict(schema=SCHEMA+'.source_certificate',status='unresolved',excluded=False,reason=parent['reason'],
        program_fingerprint=compiled['fingerprint'],parent_certificate=parent,settings=settings,flow_proof=None,
        physical_existence_proved=False,actual_optical_exclusion_proved=False,full18_recovery_proved=False)
    if base['cost_specs'] is None:return out
    proof=flow_certificate(base['row_keys'],base['values'],dict(base['cost_specs']),flows,
        sample_count=compiled['declaration']['sample_count'],axis_rms=axis_rms)
    out.update(status=proof['status'],excluded=proof['excluded'],reason=proof['reason'],flow_proof=proof,
        actual_optical_exclusion_proved=proof['excluded'])
    return out


def verify_global_half_certificate(graph,pairs,compiled,inputs,targets,flows,certificate,*,axis_rms):
    try:
        fresh=certify_global_half_source(graph,pairs,compiled,inputs,targets,flows,axis_rms=axis_rms,**certificate['settings'])
        return fresh==certificate and corners._digest(fresh)==corners._digest(certificate)
    except (ValueError,TypeError,KeyError,IndexError,AttributeError,ArithmeticError):return False


def _sample_edges(edges,count):
    parsed=[];used=set()
    for edge in edges:
        if type(edge) not in (tuple,list) or len(edge)!=3:raise ValueError('Two original samples and an exact positive weight required')
        i,j,w=edge;w=_q(w)
        if (type(i) is not int or type(j) is not int or not 0<=i<count or not 0<=j<count
                or i==j or w<=0 or tuple(sorted((i,j))) in used):raise ValueError('Distinct original unoriented sample edges required')
        used.add(tuple(sorted((i,j))));parsed.append((i,j,w))
    if not parsed:raise ValueError('At least one original sample edge required')
    return tuple(parsed)


def compile_phase_free_source(graph,edges,*,max_nodes=650000):
    """Original-source graph energy binding, with return ancestry only h_j.

    All original optical domains remain in the operation prefix. No targets,
    optical values or rotor values are instantiated during construction.
    """
    out=dict(schema=SCHEMA+'.phase_free_source',status='unresolved',reason=None,dag=None,
        actual_optical_exclusion_proved=False,physical_existence_proved=False,
        optical_expression_evaluations=0,physical_rotor_numerical_evaluations=0,observations_instantiated=0)
    try:
        ee=_sample_edges(edges,graph.n_samples)
        pairs=tuple(((i,axis),(j,axis)) for i,j,_ in ee for axis in (0,1))
        parent=compile_global_half_source(graph,pairs,max_nodes=max_nodes)
        if parent['status']!='ready':raise ValueError('Original source: '+str(parent['reason']))
        source=parent['dag'];builder=corners._Builder(source,max_nodes)
        outputs={name:arithmetic.Expr(builder,index) for name,index in source.outputs}
        inputs={node.value:arithmetic.Expr(builder,index) for index,node in enumerate(source.nodes) if node.op=='input'}
        amplitude_names=[]
        for j in (1,2,3):
            a=inputs['a'+str(j)];name=f'phase_free_v22:amplitude:{j}'
            outputs[name]=builder.clip((a.square()/(1+a.square())).sqrt(),0,1);amplitude_names.append(name)
        cache={};bindings=[]
        for i,j,w in ee:
            lag=abs(i-j);names=[]
            for prism in (1,2,3):
                if (lag,prism) not in cache:
                    h=inputs['h'+str(prism)];den=1+h.square()
                    cm1=-2*h.square()/den;si=2*h/den;co=1+cm1
                    re,im=builder.constant(0),builder.constant(0)
                    for _ in range(lag):re,im=cm1+co*re-si*im,si+si*re+co*im
                    name=f'phase_free_v22:return:{lag}:{prism}'
                    # Unit-step identity gives -re/2 in [0,1] for real h.
                    # Clipping is exact on the source, including all returns.
                    outputs[name]=builder.clip(-re/2,0,1).sqrt();cache[lag,prism]=name
                names.append(cache[lag,prism])
            bindings.append(dict(samples=(i,j),weight=w,lag=lag,return_outputs=tuple(names)))
        dag=builder.freeze(outputs)
        dependencies=flat.input_ancestors(dag,tuple(cache.values()))
        for (lag,prism),name in cache.items():
            if set(dependencies[name])!={'h'+str(prism)}:raise ValueError('Return expression has foreign or missing speed dependency')
        ad=flat.input_ancestors(dag,tuple(amplitude_names))
        if any(set(ad[name])!={'a'+str(j)} for j,name in enumerate(amplitude_names,1)):
            raise ValueError('Amplitude source dependency changed')
        dec={**parent['declaration'],'edges':ee,'pairs':pairs,'sample_ids':tuple(dict.fromkeys(v for i,j,_ in ee for v in (i,j))),
            'return_bindings':tuple(bindings),'return_dependencies':dependencies,'amplitude_outputs':tuple(amplitude_names),
            'amplitude_dependencies':ad,'parent_program_fingerprint':parent['fingerprint'],
            'original_prefix_nodes':len(source.nodes),'both_axes_required_at_every_selected_sample':True,
            'return_formula':'sqrt(clamp(-(Re(step^lag)-1)/2,0,1))',
            'return_clamp_exact_on_unit_source':True,'pair_bound_mode':'global_half',
            'data_qualification_verified':False,'phase_search_performed':False}
        if flat._fingerprint(graph)!=dec['source_fingerprint']:raise ValueError('Original source changed during phase-free compilation')
        out.update(status='ready',parent_program=parent,dag=dag,declaration=dec,settings=dict(max_nodes=max_nodes),
            fingerprint=corners._digest(dec),node_count=len(dag.nodes))
    except (ValueError,TypeError,KeyError,IndexError,AttributeError,ArithmeticError) as error:out['reason']=str(error)
    return out


def verify_phase_free_source(graph,edges,compiled):
    try:
        fresh=compile_phase_free_source(graph,edges,**compiled['settings'])
        return fresh['status']=='ready' and fresh==compiled and corners._digest(fresh)==corners._digest(compiled)
    except (ValueError,TypeError,KeyError,IndexError,AttributeError,ArithmeticError):return False


def certify_phase_free_source(graph,edges,compiled,inputs,targets,*,axis_rms,laplacian_upper=None,
        bits=128,max_nodes=650000,max_operations=2500000,max_rational_bits=16384,
        graph_max_nodes=256,graph_max_edges=20000,graph_max_operations=2000000):
    """Future whole-cell optical gate. This API is never run by v22 controls."""
    if not verify_phase_free_source(graph,edges,compiled):raise ValueError('Fresh phase-free source replay failed')
    dec=compiled['declaration'];box=flat.candidate_input_box(compiled,inputs);keys=dec['row_keys']
    if (type(targets) is not dict or set(targets)!=set(keys)
            or any(type(key) is not tuple or len(key)!=2 or any(type(v) is not int for v in key) for key in targets)):
        raise ValueError('Caller-owned original targets for both axes of every selected sample required')
    values=tuple(_q(targets[key]) for key in keys);eta=tuple(map(_q,axis_rms))
    settings=dict(laplacian_upper=laplacian_upper,bits=bits,max_nodes=max_nodes,max_operations=max_operations,
        max_rational_bits=max_rational_bits,graph_max_nodes=graph_max_nodes,graph_max_edges=graph_max_edges,
        graph_max_operations=graph_max_operations)
    guard=baseline.direct_row_qualification(box,values,tuple((i,a,()) for i,a in keys),sample_count=dec['sample_count'],axis_rms=eta)
    out=dict(schema=SCHEMA+'.phase_free_certificate',status='unresolved',excluded=False,reason='endpoint_qualification_unresolved',
        program_fingerprint=compiled['fingerprint'],inputs=box,targets=tuple(zip(keys,values)),axis_rms=eta,
        qualification=guard,evaluation=None,graph_proof=None,settings=settings,
        physical_existence_proved=False,actual_optical_exclusion_proved=False,full18_recovery_proved=False)
    if not guard['qualified']:return out
    evaluation=arithmetic.evaluate_dag(compiled['dag'],box,bits=bits,max_nodes=max_nodes,max_operations=max_operations,
        max_rational_bits=max_rational_bits,include_trace=False)
    out['evaluation']=evaluation
    if evaluation['status']!='ready':out['reason']=evaluation['reason'];return out
    intervals=evaluation['output_intervals']
    amplitudes=tuple(intervals[name] for name in dec['amplitude_outputs'])
    returns=tuple(tuple(intervals[name][1] for name in row['return_outputs']) for row in dec['return_bindings'])
    record=tuple((sample,_q(targets[sample,0]),_q(targets[sample,1])) for sample in dec['sample_ids'])
    proof=graph_energy.certify_phase_free_graph(record,dec['edges'],sample_count=dec['sample_count'],axis_rms=eta,
        response_caps=GLOBAL_PAIR_UPPER,amplitude_intervals=amplitudes,distance_interval=box['d_W'],return_caps=returns,
        pair_bound_mode='global_half',laplacian_upper=laplacian_upper,source_tag=compiled['fingerprint'],bits=bits,
        max_nodes=graph_max_nodes,max_edges=graph_max_edges,max_operations=graph_max_operations,max_rational_bits=max_rational_bits)
    if flat._fingerprint(graph)!=dec['source_fingerprint']:raise ValueError('Original source changed during phase-free certificate')
    out.update(status=proof['status'],excluded=proof['excluded'],reason=proof['reason'],graph_proof=proof,
        actual_source_binding_verified=True,actual_optical_exclusion_proved=proof['excluded'])
    return out


def verify_phase_free_certificate(graph,edges,compiled,inputs,targets,certificate,*,axis_rms):
    try:
        fresh=certify_phase_free_source(graph,edges,compiled,inputs,targets,axis_rms=axis_rms,**certificate['settings'])
        return fresh==certificate and corners._digest(fresh)==corners._digest(certificate)
    except (ValueError,TypeError,KeyError,IndexError,AttributeError,ArithmeticError):return False
