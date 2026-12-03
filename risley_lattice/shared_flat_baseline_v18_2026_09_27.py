"""Common-baseline reverse-flattening cones and exact shared RMS certificates.

Generic functions may be numerically evaluated. The original-source compiler
is symbolic; its separate numerical API is deliberately unexecuted in controls.
"""
from fractions import Fraction as F
from .partial_generator_catalog_v14_2026_09_27 import _q, _digest, _finish
from .reference_face_terminal_v17_2026_09_27 import _strict_radical_sum
from . import center_expression_arithmetic_2026_09_27 as arithmetic
from . import partial_inner_minorant_v13_2026_09_27 as partial
from . import affine_corner_minorant_v14_2026_09_27 as corners
from . import joint_row_minorant_v15_2026_09_27 as collection

LOWER=(F(1,3125),)*3
SMALL_LOWER=(F(1,3125),F(1,3125),F(8337,88000))
UPPER=(F(11,2),F(11,2),F(6))
SUPPORT='shared_flat_baseline:support'


def _interval(v):
    if type(v) not in (tuple,list) or len(v)!=2:raise ValueError('Exact interval required')
    a,b=map(_q,v)
    if a>b:raise ValueError('Reversed interval')
    return a,b


def common_baseline_profile(features,values,lower,upper,*,baseline_interval=None,max_rows=1000):
    """Exact projection onto B*1 + product(row gain intervals).

    This is complete for the declared finite row-cone relaxation, not optics.
    A returned dual uses the SAME baseline and attains the exact squared gap.
    """
    x=tuple(tuple(map(_q,row)) for row in features);y=tuple(map(_q,values))
    lo,hi=tuple(map(_q,lower)),tuple(map(_q,upper))
    if not x or len(x)!=len(y) or not lo or len(lo)!=len(hi) or any(len(v)!=len(lo) for v in x) or any(a>b for a,b in zip(lo,hi)):
        raise ValueError('Aligned nonempty feature/response/slope arrays required')
    if type(max_rows) is not int or max_rows<0:raise ValueError('Nonnegative row cap required')
    interval=None if baseline_interval is None else _interval(baseline_interval)
    context=dict(features=x,values=y,lower=lo,upper=hi,baseline_interval=interval,max_rows=max_rows)
    out=dict(schema='shared_flat_baseline_profile_v18',context=context,source_binding_verified=False,
             optical_realizability_proved=False,full18_recovery_proved=False)
    if len(x)>max_rows:return _finish(dict(out,status='unresolved',reason='row_limit'))
    offsets=tuple((sum(min(a*v,b*v) for v,a,b in zip(row,lo,hi)),
                   sum(max(a*v,b*v) for v,a,b in zip(row,lo,hi))) for row in x)
    allowed=tuple((target-b,target-a) for target,(a,b) in zip(y,offsets))
    search=interval if interval is not None else (min(a for a,b in allowed),max(b for a,b in allowed))
    points=sorted({search[0],search[1]}|{v for pair in allowed for v in pair if search[0]<=v<=search[1]})
    candidates=set(points)
    for a,b in zip(points,points[1:]):
        middle=(a+b)/2
        active=[left if middle<left else right for left,right in allowed if not left<=middle<=right]
        if active:
            mean=sum(active)/len(active)
            if a<=mean<=b:candidates.add(mean)
    def energy(baseline):return sum((max(left-baseline,F(0),baseline-right)**2 for left,right in allowed),F(0))
    optimum=min(candidates,key=lambda baseline:(energy(baseline),baseline))
    fitted=tuple(optimum+min(max(target-optimum,a),b) for target,(a,b) in zip(y,offsets))
    dual=tuple(target-fit for target,fit in zip(y,fitted));mass=sum(dual,F(0))
    if interval is None:
        if mass!=0:raise ArithmeticError('Unbounded baseline projection must have zero dual mass')
        baseline_support=F(0)
    else:baseline_support=max(mass*interval[0],mass*interval[1])
    support=baseline_support+sum(max(v*a,v*b) for v,(a,b) in zip(dual,offsets))
    deficit=sum(v*t for v,t in zip(dual,y))-support
    minimum=energy(optimum)
    if deficit!=minimum or sum(v*v for v in dual)!=minimum:
        raise ArithmeticError('Exact projection/dual identities failed')
    return _finish(dict(out,status='profiled',baseline=optimum,offset_intervals=offsets,
        allowed_baseline_intervals=allowed,fitted_values=fitted,minimum_squared_error=minimum,
        dual=dual,dual_mass=mass,dual_support=support,dual_deficit=deficit,
        relaxation_projection_verified=True,optical_feasibility_proved=False))


def verify_common_baseline_profile(features,values,lower,upper,certificate,**settings):
    try:
        actual=common_baseline_profile(features,values,lower,upper,**settings)
        return actual==certificate and _digest(actual)==_digest(certificate)
    except (ValueError,TypeError,KeyError,ArithmeticError):return False


def compile_baseline_dual(dag,rows,baseline_outputs,dual,lower_rows,upper_rows,*,max_nodes=450000):
    """Compile support for fixed signed row weights before whole-cell enclosure.

    rows=(sample,axis,(feature_output_j,...)); baselines name one output/axis.
    No shared response between incomparable 15-degree rows is assumed.
    """
    source=arithmetic._normalize_dag(dag);outputs=dict(source.outputs)
    baselines=tuple(baseline_outputs);weights=tuple(map(_q,dual))
    lower=tuple(tuple(map(_q,v)) for v in lower_rows);upper=tuple(tuple(map(_q,v)) for v in upper_rows)
    rr=[]
    if len(baselines)!=2 or any(type(v) is not str or v not in outputs for v in baselines):raise ValueError('Two actual baseline outputs required')
    for row in rows:
        if type(row) not in (tuple,list) or len(row)!=3:raise ValueError('Sample/axis/features row required')
        sample,axis,names=row;names=tuple(names)
        if type(sample) is not int or sample<0 or type(axis) is not int or axis not in (0,1):raise ValueError('Valid original row identifiers required')
        if not names or any(type(name) is not str or name not in outputs for name in names):raise ValueError('Actual feature output names required')
        rr.append((sample,axis,names))
    rr=tuple(rr)
    if not rr or len({(r[0],r[1]) for r in rr})!=len(rr) or not len(rr)==len(weights)==len(lower)==len(upper):raise ValueError('Distinct aligned rows and duals required')
    if any(len(names)!=len(lo) or len(lo)!=len(hi) or any(a>b for a,b in zip(lo,hi)) for (_,_,names),lo,hi in zip(rr,lower,upper)):raise ValueError('Aligned gain boxes required')
    context=dict(rows=rr,baseline_outputs=baselines,dual=weights,lower_rows=lower,upper_rows=upper)
    out=dict(schema='shared_flat_baseline_dual_v18',status='unresolved',reason=None,dag=None,
        context=context,source_fingerprint=arithmetic.dag_fingerprint(source),settings=dict(max_nodes=max_nodes),
        optical_source_binding_verified=False,row_qualification_verified=False)
    try:
        if type(max_nodes) is not int or max_nodes<0:raise ValueError('Nonnegative node cap required')
        if SUPPORT in outputs:raise ValueError('Reserved support output collision')
        builder=corners._Builder(source,max_nodes);total=builder.constant(0)
        masses=tuple(sum((v for v,(_,a,_) in zip(weights,rr) if a==axis),F(0)) for axis in (0,1))
        for axis,mass in enumerate(masses):
            if mass:total=total+mass*arithmetic.Expr(builder,outputs[baselines[axis]])
        for (sample,axis,names),weight,lo,hi in zip(rr,weights,lower,upper):
            for name,a,b in zip(names,lo,hi):
                value=weight*arithmetic.Expr(builder,outputs[name])
                total=total+builder.maximum(a*value,b*value)
        support_dag=builder.freeze(tuple((name,arithmetic.Expr(builder,index)) for name,index in source.outputs)+((SUPPORT,total),))
        combined=collection.compile_weighted_rows(support_dag,row_outputs=(SUPPORT,),row_weights=(F(1),),max_nodes=max_nodes)
        if combined['status']!='ready':raise ValueError(combined['reason'])
        out.update(status='ready',dag=combined['dag'],collection=combined,baseline_masses=masses,
                   original_prefix_retained=True,node_count=len(combined['dag'].nodes))
    except (ValueError,TypeError,ArithmeticError) as error:out['reason']=str(error)
    return out


def certify_baseline_dual(dag,inputs,rows,baseline_outputs,dual,lower_rows,upper_rows,values,
        *,sample_count,axis_rms,bits=128,max_nodes=450000,max_operations=1500000,max_rational_bits=16384):
    """Generic whole-cell support bound plus two separately charged RMS budgets."""
    program=compile_baseline_dual(dag,rows,baseline_outputs,dual,lower_rows,upper_rows,max_nodes=max_nodes)
    context=program['context'];y=tuple(map(_q,values));eta=tuple(map(_q,axis_rms))
    if type(sample_count) is not int or sample_count<1 or any(k>=sample_count for k,a,n in context['rows']):raise ValueError('Original sample count required')
    if len(y)!=len(context['rows']) or len(eta)!=2 or min(eta)<0:raise ValueError('Actual row values and two nonnegative RMS allowances required')
    box=partial._box(arithmetic._normalize_dag(dag),inputs)
    settings=dict(bits=bits,max_nodes=max_nodes,max_operations=max_operations,max_rational_bits=max_rational_bits)
    out=dict(schema='shared_flat_baseline_certificate_v18',status='unresolved',excluded=False,
        reason=program['reason'],program=program,inputs=box,values=y,sample_count=sample_count,
        axis_rms=eta,settings=settings,evaluation=None,optical_source_binding_verified=False,
        row_qualification_verified=False,actual_optical_exclusion_proved=False,full18_recovery_proved=False)
    if program['status']!='ready':return out
    evaluation=arithmetic.evaluate_dag(program['dag'],box,include_trace=False,**settings);out['evaluation']=evaluation
    if evaluation['status']!='ready':out['reason']=evaluation['reason'];return out
    upper,chosen=min((evaluation['output_intervals'][name][1],name) for name in program['collection']['available_outputs'])
    gap=sum(v*t for v,t in zip(context['dual'],y))-upper
    noise=tuple(sample_count*eta[axis]**2*sum((v*v for v,(_,a,_) in zip(context['dual'],context['rows']) if a==axis),F(0)) for axis in (0,1))
    excluded=_strict_radical_sum(gap,*noise)
    out.update(status='excluded' if excluded else 'unresolved',excluded=excluded,
        reason='strict_shared_RMS_gap' if excluded else 'no_strict_gap',support_upper=upper,
        selected_variant=chosen,gap=gap,separate_axis_noise_squared=noise,
        generic_row_cone_incompatibility_proved=excluded)
    return out


def verify_baseline_dual(dag,inputs,rows,baseline_outputs,dual,lower_rows,upper_rows,values,certificate,*,sample_count,axis_rms):
    try:
        actual=certify_baseline_dual(dag,inputs,rows,baseline_outputs,dual,lower_rows,upper_rows,values,
            sample_count=sample_count,axis_rms=axis_rms,**certificate['settings'])
        return actual==certificate and corners._digest(actual)==corners._digest(certificate)
    except (ValueError,TypeError,KeyError,IndexError,AttributeError,ArithmeticError):return False


def compile_all_flat_baseline_source(graph,*,row_keys=None,max_nodes=450000):
    """Authenticate original rows, then build ONLY analytic baseline and features.

    This performs symbolic compilation, never optical/rotor evaluation. Every
    compared row still requires the fifteen-degree half-margin theorem.
    """
    from . import flat_terminal_reference_source_v18_2026_09_27 as flat
    from .output_transmission_margins_2026_09_27 import _fingerprint
    out=dict(schema='all_flat_baseline_source_v18',status='unresolved',reason=None,dag=None,
        optical_expression_evaluations=0,optical_forward_calls=0,observations_instantiated=0,
        row_qualification_verified=False,actual_optical_exclusion_proved=False)
    try:
        carrier=flat.compile_flat_terminal_reference(graph,row_keys=row_keys,max_nodes=max_nodes)
        if carrier['status']!='ready':raise ValueError('Original source: '+str(carrier['reason']))
        declaration=carrier['declaration'];keys=declaration['row_keys']
        empty=arithmetic.ExpressionDAG((),(),())
        builder=corners._Builder(empty,max_nodes)
        physical={name:builder.input(name) for name in flat.INPUT_NAMES}
        outputs={};baseline_names=[]
        for axis in (0,1):
            beam=physical['b_x' if axis==0 else 'b_y'];a0=beam/(1+beam.square()).sqrt()
            base=physical['source_x' if axis==0 else 'source_y']+(6+2*physical['gap']+physical['d_W'])*beam
            for j in range(1,4):base=base+3*a0/(physical['n'+str(j)].square()-a0.square()).sqrt()
            name=f'all_flat:baseline:{axis}';outputs[name]=base;baseline_names.append(name)
        samples={k for k,axis in keys};maximum=max(samples)
        for j in range(1,4):
            wedge=physical['a'+str(j)];A=wedge/(1+wedge.square()).sqrt()
            h,p=physical['h'+str(j)],physical['p'+str(j)]
            C,S=(1-p.square())/(1+p.square()),2*p/(1+p.square())
            co,si=(1-h.square())/(1+h.square()),2*h/(1+h.square())
            for k in range(maximum+1):
                if k:
                    C,S=co*C-si*S,si*C+co*S
                    # Exact unit recurrence identities for every real h,p.
                    C,S=builder.clip(C,-1,1),builder.clip(S,-1,1)
                for axis,u in ((0,C),(1,S)):
                    if (k,axis) in keys:outputs[f'all_flat:feature:{k}:{axis}:{j}']=physical['d_W']*A*u
        dag=builder.freeze(outputs)
        if dag.input_names!=flat.INPUT_NAMES:raise ValueError('Original eighteen coordinates lost')
        rows=tuple((k,axis,tuple(f'all_flat:feature:{k}:{axis}:{j}' for j in range(1,4))) for k,axis in keys)
        dependencies=flat.input_ancestors(dag,tuple(baseline_names))
        if any(any(name.startswith(('h','p','a')) and name not in ('gap',) for name in deps) for deps in dependencies.values()):
            raise ValueError('All-flat baseline unexpectedly depends on rotor/wedge coordinates')
        source=dict(source_fingerprint=declaration['source_fingerprint'],input_names=flat.INPUT_NAMES,
            row_keys=keys,rows=rows,baseline_outputs=tuple(baseline_names),
            original_row_bindings=declaration['row_bindings'],sample_count=graph.n_samples,sample_step=graph.dt,
            candidate_input_bounds=declaration['candidate_input_bounds'],native_outer_input_bounds=declaration['native_outer_input_bounds'],
            dag_fingerprint=arithmetic.dag_fingerprint(dag),baseline_dependencies=dependencies,
            all18_coordinates_retained=True,one_common_baseline_per_axis=True,
            baseline_formula='p+(6+2*gap+d_W)*beam_tangent+3*beam_sine*sum(1/sqrt(n_j^2-beam_sine^2))',
            actual_source_row_clock_formula_binding_verified=True,original_candidate_constraints_remain_obligations=True,
            requires_every_used_row_fifteen_degree_half_margin=True,arbitrary_mixed_pair_path_assumed=False,
            weaker_lower=LOWER,direct_small_output_lower=SMALL_LOWER,upper=UPPER,
            reverse_path_theorem='REVERSE_FLATTENING_REFERENCE_CONE_V18_2026_09_27',
            reference_candidate_membership_required=False,physical_existence_proved=False,
            row_qualification_verified=False,actual_optical_exclusion_proved=False)
        if _fingerprint(graph)!=source['source_fingerprint']:raise ValueError('Source changed during compilation')
        out.update(status='ready',dag=dag,carrier=carrier,declaration=source,settings=dict(max_nodes=max_nodes),
            fingerprint=corners._digest(source),node_count=len(dag.nodes))
    except (ValueError,TypeError,KeyError,IndexError,AttributeError,ArithmeticError) as error:out['reason']=str(error)
    return out


def verify_all_flat_baseline_source(graph,compiled,*,row_keys=None):
    try:
        actual=compile_all_flat_baseline_source(graph,row_keys=row_keys,**compiled['settings'])
        return actual['status']=='ready' and actual==compiled and corners._digest(actual)==corners._digest(compiled)
    except (ValueError,TypeError,KeyError,IndexError,AttributeError,ArithmeticError):return False


def direct_row_qualification(box,values,rows,*,sample_count,axis_rms):
    """Exact scalar premise checks only; no formula, rotor or data evaluation.

    All three tangent boxes must lie inside the exact tan(15deg)=2-sqrt(3).
    Every row has the v16 absolute-output allowance including original RMS.
    """
    eta=tuple(map(_q,axis_rms));targets=tuple(map(_q,values))
    if len(eta)!=2 or min(eta)<0 or type(sample_count) is not int or sample_count<1 or len(targets)!=len(rows):raise ValueError('Aligned original RMS context required')
    wedge=[]
    for j in range(1,4):
        lo,hi=_interval(box['a'+str(j)]);cap=max(abs(lo),abs(hi))
        wedge.append(cap<2 and (2-cap)**2>=3)
    distance=_interval(box['d_W'])[0]
    threshold=distance/14-F(17501,25984)
    row_checks=[]
    for (index,axis,names),value in zip(rows,targets):
        if type(index) is not int or not 0<=index<sample_count or type(axis) is not int or axis not in (0,1):raise ValueError('Original row keys required')
        slack=threshold-abs(value)
        row_checks.append(slack>=0 and slack*slack>=sample_count*eta[axis]**2)
    return dict(qualified=distance>0 and all(wedge) and all(row_checks),wedge_boxes_inside_fifteen=tuple(wedge),
                coordinate_budget_checks=tuple(row_checks),model_output_threshold=threshold)


def certify_all_flat_baseline_source(graph,compiled,inputs,targets,dual,*,axis_rms,**settings):
    """Future numerical original-feature API: NEVER executed by source controls.

    Only direct data qualification is implemented. Inherited order-hull rows
    require a separate integrated proof and are not silently accepted here.
    """
    from . import flat_terminal_reference_source_v18_2026_09_27 as flat
    from .output_transmission_margins_2026_09_27 import _fingerprint
    keys=compiled['declaration']['row_keys']
    if not verify_all_flat_baseline_source(graph,compiled,row_keys=keys):raise ValueError('Original source replay failed')
    box=flat.candidate_input_box(compiled['carrier'],inputs)
    if type(targets) is not dict or set(targets)!=set(keys) or any(type(key) is not tuple or any(type(v) is not int for v in key) for key in targets):raise ValueError('Exact selected original target mapping required')
    values=tuple(_q(targets[key]) for key in keys);declaration=compiled['declaration']
    guard=direct_row_qualification(box,values,declaration['rows'],sample_count=declaration['sample_count'],axis_rms=axis_rms)
    out=dict(schema='all_flat_baseline_source_certificate_v18',status='unresolved',excluded=False,
        source_fingerprint=declaration['source_fingerprint'],source_program_fingerprint=compiled['fingerprint'],
        inputs=box,row_keys=keys,values=values,dual=tuple(map(_q,dual)),axis_rms=tuple(map(_q,axis_rms)),
        qualification=guard,proof=None,physical_existence_proved=False,full18_recovery_proved=False,
        actual_source_and_clock_binding_verified=True,actual_optical_exclusion_proved=False)
    if not guard['qualified']:out['reason']='direct_row_qualification_unresolved';return out
    if 'max_nodes' in settings and settings['max_nodes']!=compiled['settings']['max_nodes']:raise ValueError('Node cap changed from actual source program')
    settings=dict(settings,max_nodes=compiled['settings']['max_nodes'])
    proof=certify_baseline_dual(compiled['dag'],box,declaration['rows'],declaration['baseline_outputs'],dual,
        (SMALL_LOWER,)*len(keys),(UPPER,)*len(keys),values,sample_count=declaration['sample_count'],axis_rms=axis_rms,**settings)
    if _fingerprint(graph)!=declaration['source_fingerprint']:raise ValueError('Actual source changed during proof')
    out.update(status=proof['status'],excluded=proof['excluded'],proof=proof,
        actual_optical_exclusion_proved=proof['excluded'],reason=proof['reason'])
    return out


def verify_all_flat_baseline_certificate(graph,compiled,inputs,targets,dual,certificate,*,axis_rms):
    try:
        settings=certificate['proof']['settings'] if certificate.get('proof') is not None else {}
        actual=certify_all_flat_baseline_source(graph,compiled,inputs,targets,dual,axis_rms=axis_rms,**settings)
        return actual==certificate and corners._digest(actual)==corners._digest(certificate)
    except (ValueError,TypeError,KeyError,IndexError,AttributeError,ArithmeticError):return False
