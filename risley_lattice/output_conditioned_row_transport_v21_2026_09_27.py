"""Endpoint comparison rows and exact shared-RMS whole-cell transport.

Generic premises are not optical source certificates. No physical evaluator
is imported. Full caller DAG domains are retained by the frozen transport.
"""
from fractions import Fraction as F
from .partial_generator_catalog_v14_2026_09_27 import _q, _finish
from .shared_product_contraction_v20_2026_09_27 import _sqrt_upper
from . import center_expression_arithmetic_2026_09_27 as arithmetic
from . import affine_corner_minorant_v14_2026_09_27 as corners
from . import coupled_profile_transport_v20_2026_09_27 as transport

SCHEMA='risley.output_conditioned_row_transport.v21'
PREFIX='output_conditioned_v21:'


def comparison_constants(rate,*,mode='refined',bits=64,max_terms=256,max_rational_bits=16384):
    """Rational upper theta>=tanh(a/2), phi>=2*tanh(a/2)/a.

    theta=a/2, phi=1 are always valid fallbacks. The optional exponential
    series improves them with a rigorously bounded positive tail; resource
    failure retains the rational fallback, never a guessed coefficient.
    """
    a=_q(rate)
    if a<0 or mode not in ('rational','refined'):
        raise ValueError('Nonnegative exact rate and declared comparison mode required')
    if any(type(v)is not int or v<0 for v in (bits,max_terms,max_rational_bits)) or bits>4096 or max_rational_bits<1:
        raise ValueError('Exact bounded precision and nonnegative series budget required')
    settings=dict(mode=mode,bits=bits,max_terms=max_terms,max_rational_bits=max_rational_bits)
    theta=a/2;phi=F(1);lower=upper=None;terms=0;reason='rational_comparison'
    if not a:
        theta=F(0);lower=upper=F(1);reason='zero_rate'
    elif mode=='refined':
        term=total=F(1);reason='series_budget_fallback'
        for n in range(max_terms):
            if n:
                term=term*a/n;total+=term
            terms=n+1
            if max(term.numerator.bit_length(),term.denominator.bit_length(),total.numerator.bit_length(),total.denominator.bit_length())>max_rational_bits:
                reason='series_bit_fallback';break
            # Sum through a^n/n!, next term and geometric tail ratio a/(n+2).
            if a>=n+2:continue
            remainder=term*a/F(n+1)/(1-a/F(n+2))
            candidate=total+remainder
            if max(candidate.numerator.bit_length(),candidate.denominator.bit_length())>max_rational_bits:
                reason='series_bit_fallback';break
            lower=total;upper=candidate
            sharp=(upper-1)/(upper+1)
            theta=min(theta,sharp);phi=min(phi,2*sharp/a)
            reason='verified_series_upper'
            if upper-lower<=F(1,1<<bits):break
    return _finish(dict(schema=SCHEMA+'.constants',rate=a,theta_upper=theta,forcing_factor_upper=phi,
        settings=settings,exponential_lower=lower,exponential_upper=upper,terms=terms,reason=reason,
        zero_crossings_retained=True,interior_output_bound_assumed=False))


def verify_comparison_constants(rate,certificate):
    try:
        actual=comparison_constants(rate,**certificate['settings'])
        return actual==certificate and corners._digest(actual)==corners._digest(certificate)
    except (ValueError,TypeError,KeyError,ArithmeticError):return False


def absolute_majorant(interval):
    """The exact affine secant upper majorant of absolute value on [lo,hi]."""
    if type(interval)not in (tuple,list) or len(interval)!=2:raise ValueError('Closed exact interval required')
    lo,hi=map(_q,interval)
    if lo>hi:raise ValueError('Reversed endpoint interval')
    if lo>=0:slope,intercept=F(1),F(0)
    elif hi<=0:slope,intercept=-F(1),F(0)
    else:
        slope=(abs(hi)-abs(lo))/(hi-lo)
        intercept=(hi*abs(lo)-lo*abs(hi))/(hi-lo)
    return dict(interval=(lo,hi),slope=slope,intercept=intercept)


def endpoint_band_response_caps(output_coefficients,forcing_coefficients,endpoint_ratio):
    """Finite-path caps B+rho*A, using ONLY endpoint |F|<=rho*d.

    The full connecting path derivative premise must separately be proved.
    No assumption on interior output values is introduced.
    """
    aa=tuple(map(_q,output_coefficients));bb=tuple(map(_q,forcing_coefficients));rho=_q(endpoint_ratio)
    if not aa or len(aa)!=len(bb) or min(aa+bb+(rho,))<0:
        raise ValueError('Aligned nonnegative coefficients and endpoint ratio required')
    return _finish(dict(schema=SCHEMA+'.endpoint_band_caps',output_coefficients=aa,
        forcing_coefficients=bb,endpoint_ratio=rho,response_caps=tuple(b+rho*a for a,b in zip(aa,bb)),
        interior_output_band_assumed=False,connecting_path_required=True,physical_derivative_source_verified=False))


def _context(dag,row_ids,row_keys,values,sample_count,axis_rms,edges,noise_bits):
    source=arithmetic._normalize_dag(dag);ids=tuple(row_ids);keys=tuple(tuple(v) for v in row_keys)
    y=tuple(map(_q,values));eta=tuple(map(_q,axis_rms))
    if (not ids or any(type(v)is not str or not v for v in ids) or len(set(ids))!=len(ids)
            or len(keys)!=len(ids) or len(y)!=len(ids) or len(set(keys))!=len(keys)
            or type(sample_count)is not int or sample_count<1):raise ValueError('Aligned original row IDs, keys, data and sample count required')
    if any(len(v)!=2 or type(v[0])is not int or not 0<=v[0]<sample_count or type(v[1])is not int or v[1]not in (0,1) for v in keys):
        raise ValueError('Distinct original sample/axis keys required')
    if len(eta)!=2 or min(eta)<0 or type(noise_bits)is not int or not 0<=noise_bits<=4096:
        raise ValueError('Two nonnegative RMS allowances and exact root precision required')
    radii=tuple(_sqrt_upper(sample_count*v*v,noise_bits) for v in eta)
    intervals=tuple((v-radii[a],v+radii[a]) for v,(_,a) in zip(y,keys))
    declared=[];names=dict(source.outputs)
    for edge in edges:
        if type(edge)is not dict or set(edge)!={'id','left','right','rate_upper','forcing_outputs','forcing_constant_output'}:
            raise ValueError('Complete exact path declaration required')
        label=edge['id'];left=edge['left'];right=edge['right'];a=_q(edge['rate_upper'])
        outputs=tuple(edge['forcing_outputs']);constant=edge['forcing_constant_output']
        if (type(label)is not str or not label or label in {e['id'] for e in declared}
                or type(left)is not str or type(right)is not str or left not in ids or right not in ids or left==right
                or keys[ids.index(left)][1]!=keys[ids.index(right)][1] or a<0):
            raise ValueError('Distinct declared same-axis endpoints and nonnegative rate required')
        if len(outputs)!=4 or any(type(v)is not str or v not in names for v in outputs+(constant,)):
            raise ValueError('Four product coefficient outputs and constant output required')
        declared.append(dict(id=label,left=left,right=right,rate_upper=a,forcing_outputs=outputs,forcing_constant_output=constant))
    if not declared:raise ValueError('At least one path comparison required')
    return source,dict(row_ids=ids,row_keys=keys,values=y,sample_count=sample_count,axis_rms=eta,
        individual_error_radius_upper=radii,endpoint_intervals=intervals,
        absolute_majorants=tuple(absolute_majorant(v) for v in intervals),edges=tuple(declared))


def compile_output_conditioned_rows(dag,*,row_ids,row_keys,values,sample_count,axis_rms,edges,
        comparison_mode='refined',comparison_bits=64,max_terms=256,noise_bits=64,max_nodes=650000,max_rational_bits=16384):
    """Compile constant output rows and varying bounded-product coefficients.

    Path admission and |f'|<=a|f|+b remain caller hypotheses. Necessary
    endpoint intervals are derived from the SAME original RMS context.
    Nonnegative forcing coefficients are checked by the numerical wrapper.
    """
    out=dict(schema=SCHEMA+'.program',status='unresolved',reason=None,dag=None,
        path_derivative_source_verified=False,actual_source_binding_verified=False,
        actual_optical_exclusion_proved=False,full18_recovery_proved=False)
    try:
        source,context=_context(dag,row_ids,row_keys,values,sample_count,axis_rms,edges,noise_bits)
        if type(max_nodes)is not int or max_nodes<0:raise ValueError('Exact nonnegative node limit required')
        if any(name.startswith(PREFIX) for name,_ in source.outputs):raise ValueError('Reserved output prefix collision')
        builder=corners._Builder(source,max_nodes)
        outputs={name:arithmetic.Expr(builder,index) for name,index in source.outputs}
        zero=builder.constant(0);zero_name=PREFIX+'zero';outputs[zero_name]=zero
        rows=[];labels=[];proofs=[];major=context['absolute_majorants'];ids=context['row_ids']
        for edge_index,edge in enumerate(context['edges']):
            proof=comparison_constants(edge['rate_upper'],mode=comparison_mode,bits=comparison_bits,max_terms=max_terms,max_rational_bits=max_rational_bits)
            proofs.append(proof);theta=proof['theta_upper'];phi=proof['forcing_factor_upper']
            i=ids.index(edge['left']);j=ids.index(edge['right'])
            product_names=[]
            for column,name in enumerate(edge['forcing_outputs']):
                dest=PREFIX+str(edge_index)+':product'+str(column)
                outputs[dest]=-phi*outputs[name];product_names.append(dest)
            rhs=PREFIX+str(edge_index)+':rhs'
            outputs[rhs]=phi*outputs[edge['forcing_constant_output']]+theta*(major[i]['intercept']+major[j]['intercept'])
            for sign in (1,-1):
                weights=[F(0)]*len(ids)
                weights[i]=-sign-theta*major[i]['slope'];weights[j]=sign-theta*major[j]['slope']
                rows.append(dict(row_coefficients=tuple(weights),baseline_coefficients=(F(0),F(0)),product_outputs=tuple(product_names),rhs_output=rhs))
                labels.append('comparison:'+edge['id']+(':+ ' if sign==1 else ':- ').strip())
        # These necessary row intervals can be used in the same dual, but
        # never replace the one original separate-axis RMS support.
        for i,(lo,hi) in enumerate(context['endpoint_intervals']):
            for sign,rhsvalue in ((1,hi),(-1,-lo)):
                name=PREFIX+'endpoint'+str(i)+('upper' if sign==1 else 'lower');outputs[name]=builder.constant(rhsvalue)
                weights=tuple(F(sign) if j==i else F(0) for j in range(len(ids)))
                rows.append(dict(row_coefficients=weights,baseline_coefficients=(F(0),F(0)),product_outputs=(zero_name,)*4,rhs_output=name))
                labels.append('endpoint:'+ids[i]+(':upper' if sign==1 else ':lower'))
        out.update(status='ready',dag=builder.freeze(outputs),context=context,inequalities=tuple(rows),
            inequality_ids=tuple(labels),comparison_certificates=tuple(proofs),
            source_fingerprint=arithmetic.dag_fingerprint(source),original_operation_prefix_retained=True,
            settings=dict(comparison_mode=comparison_mode,comparison_bits=comparison_bits,max_terms=max_terms,
                noise_bits=noise_bits,max_nodes=max_nodes,max_rational_bits=max_rational_bits))
    except (ValueError,TypeError,KeyError,IndexError,AttributeError,ArithmeticError) as error:out['reason']=str(error)
    return out


def certify_output_conditioned_transport(dag,inputs,*,row_ids,row_keys,values,sample_count,axis_rms,edges,
        multipliers,distance_interval,amplitude_intervals,comparison_mode='refined',comparison_bits=64,
        max_terms=256,noise_bits=64,bits=128,max_nodes=650000,max_operations=2500000,max_rational_bits=16384):
    settings=dict(comparison_mode=comparison_mode,comparison_bits=comparison_bits,max_terms=max_terms,
        noise_bits=noise_bits,bits=bits,max_nodes=max_nodes,max_operations=max_operations,max_rational_bits=max_rational_bits)
    program=compile_output_conditioned_rows(dag,row_ids=row_ids,row_keys=row_keys,values=values,
        sample_count=sample_count,axis_rms=axis_rms,edges=edges,**{k:v for k,v in settings.items() if k not in ('bits','max_operations')})
    out=dict(schema=SCHEMA+'.certificate',status='unresolved',reason=program['reason'],excluded=False,
        program=program,forcing_evaluation=None,transport=None,settings=settings,
        path_derivative_source_verified=False,actual_source_binding_verified=False,
        actual_optical_exclusion_proved=False,full18_recovery_proved=False)
    if program['status']!='ready':return out
    evaluation=arithmetic.evaluate_dag(dag,inputs,bits=bits,max_nodes=max_nodes,max_operations=max_operations,
        max_rational_bits=max_rational_bits,include_trace=False)
    out['forcing_evaluation']=evaluation
    if evaluation['status']!='ready':out['reason']=evaluation['reason'];return out
    names={name for edge in program['context']['edges'] for name in edge['forcing_outputs']+(edge['forcing_constant_output'],)}
    if any(evaluation['output_intervals'][name][0]<0 for name in names):
        out['reason']='nonnegative_forcing_unproved';return out
    proof=transport.certify_profile_transport(program['dag'],inputs,row_ids=program['context']['row_ids'],
        row_axes=tuple(a for _,a in program['context']['row_keys']),inequalities=program['inequalities'],
        multipliers=multipliers,distance_interval=distance_interval,amplitude_intervals=amplitude_intervals,
        values=values,sample_count=sample_count,axis_rms=axis_rms,bits=bits,max_nodes=max_nodes,
        max_operations=max_operations,max_rational_bits=max_rational_bits)
    out.update(transport=proof,excluded=proof['excluded'],status=proof['status'],reason=proof['reason'],
        forcing_nonnegative_verified=True,original_separate_axis_RMS_charged_once=True,
        endpoint_intervals_are_necessary_only=True)
    return out


def verify_output_conditioned_transport(dag,inputs,certificate,**context):
    try:
        actual=certify_output_conditioned_transport(dag,inputs,**context,**certificate['settings'])
        return actual==certificate and corners._digest(actual)==corners._digest(certificate)
    except (ValueError,TypeError,KeyError,IndexError,AttributeError,ArithmeticError):return False
