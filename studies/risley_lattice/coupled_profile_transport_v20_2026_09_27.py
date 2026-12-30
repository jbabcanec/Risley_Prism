"""Whole-cell transport of fixed duals for generic coupled row profiles.

Only the inequality coefficients depend on the nonlinear DAG inputs.  The
unbounded row/baseline coefficients are exact constants.  Caller-supplied
inequalities are premises, not authenticated optical statements.
"""
from fractions import Fraction as F
from . import center_expression_arithmetic_2026_09_27 as arithmetic
from . import affine_corner_minorant_v14_2026_09_27 as corners
from . import partial_inner_minorant_v13_2026_09_27 as partial
from . import rotor_product_support_v19_2026_09_27 as products
from . import shared_flat_baseline_v18_2026_09_27 as baseline

SCHEMA='risley.coupled_profile_transport.v20'
OUTPUTS=tuple('coupled_profile_transport:corner:'+str(i) for i in range(16))


def _normalize(dag,row_ids,row_axes,inequalities,multipliers,distance_interval,amplitude_intervals):
    source=arithmetic._normalize_dag(dag);ids=tuple(row_ids);axes=tuple(row_axes)
    if not ids or any(type(x) is not str or not x for x in ids) or len(set(ids))!=len(ids):
        raise ValueError('Distinct nonempty generic row identifiers required')
    if len(axes)!=len(ids) or any(type(a) is not int or a not in (0,1) for a in axes):
        raise ValueError('One exact axis per row required')
    rows=[];names=dict(source.outputs)
    for row in inequalities:
        if type(row) is not dict or set(row)!={'row_coefficients','baseline_coefficients','product_outputs','rhs_output'}:
            raise ValueError('Complete constant-row/constant-baseline/symbolic-product inequality required')
        aa=tuple(partial._q(v) for v in row['row_coefficients'])
        gg=tuple(partial._q(v) for v in row['baseline_coefficients'])
        cc=tuple(row['product_outputs']);bb=row['rhs_output']
        if len(aa)!=len(ids) or len(gg)!=2 or len(cc)!=4:
            raise ValueError('Wrong row, baseline or four-product dimension')
        if any(type(v) is not str or v not in names for v in cc+(bb,)):
            raise ValueError('Coefficient and right-side outputs must belong to this DAG')
        rows.append(dict(row_coefficients=aa,baseline_coefficients=gg,product_outputs=cc,rhs_output=bb))
    alpha=tuple(partial._q(v) for v in multipliers)
    if not rows or len(alpha)!=len(rows) or any(v<0 for v in alpha):
        raise ValueError('One nonnegative multiplier per inequality required')
    weights=tuple(sum((a*r['row_coefficients'][j] for a,r in zip(alpha,rows)),F(0)) for j in range(len(ids)))
    mass=tuple(sum((a*r['baseline_coefficients'][j] for a,r in zip(alpha,rows)),F(0)) for j in range(2))
    if mass!=(0,0):raise ValueError('Each unbounded baseline must cancel exactly')
    distance=partial._pair(distance_interval);amplitudes=tuple(partial._pair(v) for v in amplitude_intervals)
    vertices=products.product_vertices(distance,amplitudes)
    return source,dict(row_ids=ids,row_axes=axes,inequalities=tuple(rows),multipliers=alpha,
        row_weights=weights,baseline_residual=mass,distance_interval=distance,amplitude_intervals=amplitudes,
        product_vertices=vertices)


def compile_profile_transport(dag,*,row_ids,row_axes,inequalities,multipliers,distance_interval,amplitude_intervals,max_nodes=650000):
    out=dict(schema=SCHEMA+'.program',status='unresolved',reason=None,dag=None,
        caller_inequality_provenance_verified=False,actual_source_binding_verified=False,
        actual_optical_exclusion_proved=False,full18_recovery_proved=False)
    try:
        source,context=_normalize(dag,row_ids,row_axes,inequalities,multipliers,distance_interval,amplitude_intervals)
        if type(max_nodes) is not int or max_nodes<0:raise ValueError('Exact nonnegative node cap required')
        if any(v in dict(source.outputs) for v in OUTPUTS):raise ValueError('Reserved output name collision')
        builder=corners._Builder(source,max_nodes)
        outputs={name:arithmetic.Expr(builder,index) for name,index in source.outputs}
        rhs=builder.constant(0);coefficients=[builder.constant(0) for _ in range(4)]
        for weight,row in zip(context['multipliers'],context['inequalities']):
            if weight:
                rhs=rhs+weight*outputs[row['rhs_output']]
                for j,name in enumerate(row['product_outputs']):coefficients[j]=coefficients[j]+weight*outputs[name]
        for name,vertex in zip(OUTPUTS,context['product_vertices']):
            value=rhs
            for factor,coefficient in zip(vertex,coefficients):
                if factor:value=value-factor*coefficient
            outputs[name]=value
        program=builder.freeze(outputs)
        out.update(status='ready',dag=program,context=context,settings=dict(max_nodes=max_nodes),
            source_fingerprint=arithmetic.dag_fingerprint(source),all16_corners_retained=True,
            original_operation_prefix_retained=True,fixed_multipliers_across_entire_cell=True,
            exact_unbounded_baseline_cancellation=True)
    except (ValueError,TypeError,KeyError,IndexError,AttributeError,ArithmeticError) as error:out['reason']=str(error)
    return out


def certify_profile_transport(dag,inputs,*,row_ids,row_axes,inequalities,multipliers,distance_interval,
        amplitude_intervals,values,sample_count,axis_rms,bits=128,max_nodes=650000,max_operations=2500000,max_rational_bits=16384):
    settings=dict(bits=bits,max_nodes=max_nodes,max_operations=max_operations,max_rational_bits=max_rational_bits)
    program=compile_profile_transport(dag,row_ids=row_ids,row_axes=row_axes,inequalities=inequalities,
        multipliers=multipliers,distance_interval=distance_interval,amplitude_intervals=amplitude_intervals,max_nodes=max_nodes)
    out=dict(schema=SCHEMA+'.certificate',status='unresolved',reason=program['reason'],excluded=False,
        program=program,evaluation=None,settings=settings,caller_inequality_provenance_verified=False,
        actual_source_binding_verified=False,actual_optical_exclusion_proved=False,full18_recovery_proved=False)
    if program['status']!='ready':return out
    context=program['context'];yy=tuple(partial._q(v) for v in values);eta=tuple(partial._q(v) for v in axis_rms)
    if len(yy)!=len(context['row_ids']) or len(eta)!=2 or min(eta)<0:
        raise ValueError('One exact value per generic row and two nonnegative axis RMS bounds required')
    if type(sample_count) is not int or sample_count<1 or any(context['row_axes'].count(a)>sample_count for a in (0,1)):
        raise ValueError('Original sample count must cover every selected axis row')
    box=partial._box(program['dag'],inputs)
    weights=context['row_weights'];noise=tuple(sample_count*eta[a]**2*sum((w*w for w,axis in zip(weights,context['row_axes']) if axis==a),F(0)) for a in (0,1))
    rhs=sum((w*y for w,y in zip(weights,yy)),F(0))
    out.update(inputs=box,values=yy,sample_count=sample_count,axis_rms=eta,noise_squared=noise,row_functional=rhs)
    evaluation=arithmetic.evaluate_dag(program['dag'],box,include_trace=False,**settings);out['evaluation']=evaluation
    if evaluation['status']!='ready':out['reason']=evaluation['reason'];return out
    bounds=tuple(evaluation['output_intervals'][name][1] for name in OUTPUTS)
    support=max(bounds);gap=rhs-support;excluded=baseline._strict_radical_sum(gap,*noise)
    out.update(status='excluded' if excluded else 'unresolved',excluded=excluded,
        reason='strict_whole_cell_dual_gap' if excluded else 'no_strict_gap',corner_upper_bounds=bounds,
        support_upper=support,gap=gap)
    return out


def verify_profile_transport(dag,inputs,certificate,**context):
    try:
        fresh=certify_profile_transport(dag,inputs,**context,**certificate['settings'])
        return fresh==certificate and corners._digest(fresh)==corners._digest(certificate)
    except (ValueError,TypeError,KeyError,IndexError,AttributeError,ArithmeticError):return False
