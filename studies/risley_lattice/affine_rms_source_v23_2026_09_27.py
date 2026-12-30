"""Shared-source polynomial RMS lower certificates; optical use stays symbolic.

The added determinant is polynomial in actual source coefficients and formal
data. A strictly positive ridge is charged back by four times its value.
No rank assumption, fitted optical observation, or physical existence follows
from compilation. Numerical source entry points are for later authorized use.
"""
from fractions import Fraction as F

from . import center_expression_arithmetic_2026_09_27 as arithmetic
from . import center_extension_compiler_2026_09_27 as extension
from . import joint_row_minorant_v15_2026_09_27 as collection
from .affine_corner_minorant_v14_2026_09_27 import _Builder, _digest
from .output_transmission_margins_2026_09_27 import _fingerprint
from .poly_dual import exact_rational

SCHEMA='risley.affine_rms_source.v23'
SURPLUS=SCHEMA+':surplus'
DENOMINATOR=SCHEMA+':gram_determinant'
TARGET_PREFIX=SCHEMA+':target:'
NOISE_NAMES=(SCHEMA+':eta_x',SCHEMA+':eta_y')


def _q(value):
    if type(value) is bool:raise ValueError('Boolean rational aliases are refused')
    return exact_rational(value)


def _settings(axis_weights,ridge,mu_plus,mu_minus):
    weights=tuple(_q(v) for v in axis_weights)
    if len(weights)!=2 or min(weights)<0 or sum(weights)!=1:
        raise ValueError('Two nonnegative axis weights summing exactly to one required')
    delta=_q(ridge)
    if delta<=0:raise ValueError('Strictly positive charged ridge required')
    plus=tuple(_q(v) for v in mu_plus);minus=tuple(_q(v) for v in mu_minus)
    if len(plus)!=4 or len(minus)!=4 or min(plus+minus)<0:
        raise ValueError('Four nonnegative upper and lower box multipliers required')
    return weights,delta,plus,minus


def _context(source,row_outputs,row_keys,affine_box,sample_count):
    source=arithmetic._normalize_dag(source)
    if type(sample_count) is not int or sample_count<1:
        raise ValueError('Original positive sample count required')
    keys=tuple(tuple(k) for k in row_keys)
    if not keys or len(set(keys))!=len(keys) or any(len(k)!=2 or
        any(type(j) is not int for j in k) or not 0<=k[0]<sample_count or k[1] not in (0,1) for k in keys):
        raise ValueError('Distinct original sample/axis keys required')
    outputs=dict(source.outputs)
    rows=tuple((r[0],tuple(r[1])) for r in row_outputs)
    if len(rows)!=len(keys) or any(len(a)!=4 or any(type(n) is not str or n not in outputs for n in (b,)+a) for b,a in rows):
        raise ValueError('Actual beta and four coefficient outputs required per row')
    box=tuple(tuple(_q(v) for v in pair) for pair in affine_box)
    if len(box)!=4 or any(len(pair)!=2 or pair[0]>pair[1] for pair in box):
        raise ValueError('Four closed finite affine intervals required')
    return source,rows,keys,box


def _determinant(builder,matrix):
    """Subset expansion: n*2**(n-1) products, no division or pivot premise."""
    size=len(matrix);cache={0:builder.constant(1)}
    def solve(mask):
        if mask not in cache:
            row=size-mask.bit_count();answer=builder.constant(0);sign=1
            for col in range(size):
                if mask & (1<<col):
                    term=matrix[row][col]*solve(mask^(1<<col))
                    answer=answer+term if sign==1 else answer-term
                    sign=-sign
            cache[mask]=answer
        return cache[mask]
    return solve((1<<size)-1)


def compile_rms_program(source,row_outputs,row_keys,affine_box,*,sample_count,
                        axis_weights=(F(1,2),F(1,2)),ridge=F(1,1024),
                        mu_plus=(0,0,0,0),mu_minus=(0,0,0,0),max_nodes=400000):
    """Generic symbolic compiler; targets and the two RMS allowances stay formal."""
    result=dict(schema=SCHEMA+'.program',status='unresolved',reason=None,dag=None,
                source_binding_verified=False,physical_existence_proved=False,
                actual_optical_exclusion_proved=False)
    try:
        if type(max_nodes) is not int or max_nodes<0:raise ValueError('Nonnegative node cap required')
        source,rows,keys,box=_context(source,row_outputs,row_keys,affine_box,sample_count)
        weights,delta,plus,minus=_settings(axis_weights,ridge,mu_plus,mu_minus)
        names=tuple(TARGET_PREFIX+str(k)+':'+str(a) for k,a in keys)
        if set(names+NOISE_NAMES)&set(source.input_names):raise ValueError('Reserved formal data inputs collide with source')
        builder=_Builder(source,max_nodes);zero=builder.constant(0)
        outputs={name:arithmetic.Expr(builder,j) for name,j in source.outputs}
        targets=tuple(builder.input(name) for name in names)
        noises=tuple(builder.input(name) for name in NOISE_NAMES)
        midpoint=tuple((lo+hi)/2 for lo,hi in box);radius=tuple((hi-lo)/2 for lo,hi in box)
        matrix=[];rhs=[]
        for (beta,coeffs),target in zip(rows,targets):
            coefficients=tuple(outputs[name] for name in coeffs)
            matrix.append(tuple(c*r for c,r in zip(coefficients,radius)))
            rhs.append(target-outputs[beta]-sum((c*m for c,m in zip(coefficients,midpoint)),zero))
        G=tuple(tuple(sum((weights[key[1]]*row[j]*row[k] for row,key in zip(matrix,keys)),zero)
                      +(delta if j==k else 0) for k in range(4)) for j in range(4))
        h=tuple(sum((weights[key[1]]*row[j]*b for row,b,key in zip(matrix,rhs,keys)),zero) for j in range(4))
        c=sum((weights[key[1]]*b.square() for b,key in zip(rhs,keys)),zero)
        budget=sample_count*sum((weight*eta.square() for weight,eta in zip(weights,noises)),zero)
        v=tuple(h[j]+(minus[j]-plus[j])/2 for j in range(4))
        corner=c-sum(plus+minus)-4*delta-budget
        block=tuple(G[j]+(v[j],) for j in range(4))+(v+(corner,),)
        outputs[DENOMINATOR]=_determinant(builder,G)
        outputs[SURPLUS]=_determinant(builder,block)
        dag=builder.freeze(outputs)
        context=dict(row_outputs=rows,row_keys=keys,sample_count=sample_count,affine_box=box,
                     midpoint=midpoint,radius=radius,axis_weights=weights,ridge=delta,
                     mu_plus=plus,mu_minus=minus,regularization_charge=4*delta,
                     denominator_lower=delta**4,formal_target_names=names,
                     formal_noise_names=NOISE_NAMES,formal_data=True,
                     one_original_separate_axis_RMS_budget=True,
                     source_dag_fingerprint=arithmetic.dag_fingerprint(source),
                     original_prefix_nodes=len(source.nodes),determinant_dimensions=(4,5),
                     determinant_products=4*2**3+5*2**4,rank_assumption=False,
                     source_binding_verified=False,physical_existence_proved=False)
        result.update(status='ready',dag=dag,context=context,node_count=len(dag.nodes),
                      settings=dict(max_nodes=max_nodes),fingerprint=_digest(context))
    except (ValueError,TypeError,KeyError,IndexError,AttributeError,ArithmeticError) as error:
        result['reason']=str(error)
    return result


def verify_rms_program(source,program,row_outputs,row_keys,affine_box,*,sample_count,
                       axis_weights=(F(1,2),F(1,2)),ridge=F(1,1024),
                       mu_plus=(0,0,0,0),mu_minus=(0,0,0,0)):
    try:
        fresh=compile_rms_program(source,row_outputs,row_keys,affine_box,sample_count=sample_count,
                    axis_weights=axis_weights,ridge=ridge,mu_plus=mu_plus,mu_minus=mu_minus,
                    **program['settings'])
        return fresh['status']=='ready' and fresh==program and _digest(fresh)==_digest(program)
    except (ValueError,TypeError,KeyError,IndexError,AttributeError,ArithmeticError):return False


def _data(context,targets,axis_rms):
    keys=context['row_keys']
    if type(targets) is not dict or set(targets)!=set(keys) or any(type(key) is not tuple or
        len(key)!=2 or any(type(j) is not int for j in key) for key in targets):
        raise ValueError('Caller-owned exact original row-keyed data required')
    target=tuple(_q(targets[key]) for key in keys);eta=tuple(_q(v) for v in axis_rms)
    if len(eta)!=2 or min(eta)<0:raise ValueError('Two nonnegative original RMS allowances required')
    return target,eta


def enclose_rms_program(source,inputs,targets,row_outputs,row_keys,affine_box,*,sample_count,
                        axis_rms,axis_weights=(F(1,2),F(1,2)),ridge=F(1,1024),
                        mu_plus=(0,0,0,0),mu_minus=(0,0,0,0),compiled=None,
                        bits=128,max_nodes=400000,max_operations=2000000,max_rational_bits=32768,
                        max_collection_terms=256,max_collection_operations=200000):
    """Numerical generic whole-cell enclosure; only unrelated generic controls run it."""
    fail=dict(status='unresolved',reason=None,excluded=False,source_binding_verified=False,
              physical_existence_proved=False,actual_optical_exclusion_proved=False)
    try:
        if compiled is None:compiled=compile_rms_program(source,row_outputs,row_keys,affine_box,
                    sample_count=sample_count,axis_weights=axis_weights,ridge=ridge,
                    mu_plus=mu_plus,mu_minus=mu_minus,max_nodes=max_nodes)
        if not verify_rms_program(source,compiled,row_outputs,row_keys,affine_box,
                    sample_count=sample_count,axis_weights=axis_weights,ridge=ridge,
                    mu_plus=mu_plus,mu_minus=mu_minus):raise ValueError('Actual RMS program did not verify')
        if type(inputs) is not dict or set(inputs)!=set(source.input_names):raise ValueError('Complete actual source input map required')
        target,eta=_data(compiled['context'],targets,axis_rms)
        actual=dict(inputs)
        actual.update(zip(compiled['context']['formal_target_names'],target))
        actual.update(zip(NOISE_NAMES,eta))
        if any(type(v) is not int or v<0 for v in (max_collection_terms,max_collection_operations)):
            raise ValueError('Nonnegative exact collection limits required')
        extra=None;dag=compiled['dag'];surpluses=(SURPLUS,)
        if max_collection_terms:
            extra=collection.compile_weighted_rows(dag,row_outputs=(SURPLUS,),row_weights=(F(1),),
                        max_nodes=max_nodes,max_terms=max_collection_terms,max_source_terms=max_collection_terms,
                        max_polynomial_operations=max_collection_operations,max_rational_bits=max_rational_bits,max_degree=64)
            if extra['status']!='ready':raise ArithmeticError(extra['reason'])
            dag=extra['dag']
            if extra['collection_status']=='ready':surpluses+=(collection.COLLECTED,)
        evaluated=arithmetic.evaluate_dag(dag,actual,bits=bits,max_nodes=max_nodes,
                    max_operations=max_operations,max_rational_bits=max_rational_bits,include_trace=False)
        if evaluated['status']!='ready':raise ArithmeticError(evaluated['reason'])
        intervals=tuple(evaluated['output_intervals'][name] for name in surpluses)
        interval=(max(v[0] for v in intervals),min(v[1] for v in intervals))
        if interval[0]>interval[1]:raise ArithmeticError('Inconsistent exact-expression enclosures')
        return dict(fail,status='ready',compiled=compiled,evaluation=evaluated,
                    collection=extra,surplus_output_names=surpluses,
                    enclosure_settings=dict(bits=bits,max_nodes=max_nodes,max_operations=max_operations,
                        max_rational_bits=max_rational_bits,max_collection_terms=max_collection_terms,
                        max_collection_operations=max_collection_operations),
                    inputs=dict(inputs),targets=tuple(zip(compiled['context']['row_keys'],target)),
                    axis_rms=eta,surplus_interval=interval,excluded=interval[0]>0,
                    original_sample_count=sample_count,whole_nonlinear_cell_enclosed=True)
    except (ValueError,TypeError,KeyError,IndexError,AttributeError,ArithmeticError) as error:
        fail['reason']=str(error);return fail


def verify_rms_enclosure(source,inputs,targets,proof,row_outputs,row_keys,affine_box,*,sample_count,
                         axis_rms,axis_weights=(F(1,2),F(1,2)),ridge=F(1,1024),
                         mu_plus=(0,0,0,0),mu_minus=(0,0,0,0)):
    try:
        settings=proof['enclosure_settings']
        fresh=enclose_rms_program(source,inputs,targets,row_outputs,row_keys,affine_box,
                    sample_count=sample_count,axis_rms=axis_rms,axis_weights=axis_weights,ridge=ridge,
                    mu_plus=mu_plus,mu_minus=mu_minus,compiled=proof['compiled'],**settings)
        return fresh['status']=='ready' and fresh==proof and _digest(fresh)==_digest(proof)
    except (ValueError,TypeError,KeyError,IndexError,AttributeError,ArithmeticError):return False


def compile_optical_rms(graph,*,row_keys=None,data_radius=None,
                        axis_weights=(F(1,2),F(1,2)),ridge=F(1,1024),
                        mu_plus=(0,0,0,0),mu_minus=(0,0,0,0),max_nodes=400000):
    """Actual optical source compilation only; no observations are instantiated."""
    result=dict(schema=SCHEMA+'.optical',status='unresolved',reason=None,program=None,
                physical_existence_proved=False,actual_optical_exclusion_proved=False,
                optical_numerical_evaluations=0,observations_instantiated=0)
    try:
        source=extension.compile_center_extension(graph,row_keys=row_keys,data_radius=data_radius,max_nodes=max_nodes)
        if source['status']!='ready':raise ValueError('source:'+source['reason'])
        d=source['declaration'];rows=tuple((r['beta'],r['matrix']) for r in d['row_bindings'])
        program=compile_rms_program(source['dag'],rows,d['row_keys'],d['affine_bounds'],
                    sample_count=d['sample_count'],axis_weights=axis_weights,ridge=ridge,
                    mu_plus=mu_plus,mu_minus=mu_minus,max_nodes=max_nodes)
        if program['status']!='ready':raise ValueError('program:'+program['reason'])
        weights,delta,plus,minus=_settings(axis_weights,ridge,mu_plus,mu_minus)
        declaration=dict(source_fingerprint=d['source_fingerprint'],row_bindings=d['row_bindings'],
                    row_keys=d['row_keys'],sample_count=d['sample_count'],rational_sample_step=d['rational_sample_step'],
                    input_names=d['input_names'],input_bounds=d['input_bounds'],
                    nonlinear_indices=d['nonlinear_indices'],affine_indices=d['affine_indices'],
                    affine_bounds=d['affine_bounds'],full_native_affine_box_retained=True,
                    all18_parameters_retained=True,source_extra_constraints_retained_for_exclusion=True,
                    source_agreement_scope=d['agreement_scope'],data_radius=d['data_radius'],
                    axis_weights=weights,ridge=delta,mu_plus=plus,mu_minus=minus,
                    rank_assumption=False,regularization_charge=4*delta,
                    formal_target_names=program['context']['formal_target_names'],formal_noise_names=NOISE_NAMES,
                    original_RMS_budget_retained=True,source_binding_verified=True,data_cap_verified=False,
                    generic_program_physical_provenance_claimed=False,physical_existence_proved=False)
        if _fingerprint(graph)!=d['source_fingerprint']:raise ValueError('Source mutated during compilation')
        result.update(status='ready',source=source,program=program,declaration=declaration,
                      settings=dict(max_nodes=max_nodes),fingerprint=_digest(declaration))
    except (ValueError,TypeError,KeyError,IndexError,AttributeError,ArithmeticError) as error:result['reason']=str(error)
    return result


def verify_optical_rms(graph,compiled,*,row_keys=None,data_radius=None,
                       axis_weights=(F(1,2),F(1,2)),ridge=F(1,1024),mu_plus=(0,0,0,0),mu_minus=(0,0,0,0)):
    try:
        fresh=compile_optical_rms(graph,row_keys=row_keys,data_radius=data_radius,axis_weights=axis_weights,
                    ridge=ridge,mu_plus=mu_plus,mu_minus=mu_minus,**compiled['settings'])
        return fresh['status']=='ready' and fresh==compiled and _digest(fresh)==_digest(compiled)
    except (ValueError,TypeError,KeyError,IndexError,AttributeError,ArithmeticError):return False


def certify_optical_rms(graph,inputs,targets,*,axis_rms,row_keys=None,data_radius=None,
                        axis_weights=(F(1,2),F(1,2)),ridge=F(1,1024),mu_plus=(0,0,0,0),mu_minus=(0,0,0,0),
                        compiled=None,bits=128,max_nodes=400000,max_operations=2000000,max_rational_bits=32768,
                        max_collection_terms=256,max_collection_operations=200000):
    """Future numerical optical API. Never called by the v23 optical controls."""
    fail=dict(status='unresolved',reason=None,actual_optical_exclusion_proved=False,physical_existence_proved=False)
    try:
        if compiled is None:compiled=compile_optical_rms(graph,row_keys=row_keys,data_radius=data_radius,
                    axis_weights=axis_weights,ridge=ridge,mu_plus=mu_plus,mu_minus=mu_minus,max_nodes=max_nodes)
        if not verify_optical_rms(graph,compiled,row_keys=row_keys,data_radius=data_radius,
                    axis_weights=axis_weights,ridge=ridge,mu_plus=mu_plus,mu_minus=mu_minus):
            raise ValueError('Actual optical RMS source failed fresh replay')
        d=compiled['declaration'];box=extension._inputs(compiled['source'],inputs)
        values,eta=_data(compiled['program']['context'],targets,axis_rms)
        if data_radius is not None:
            radius=_q(data_radius)
            for value,(_,axis) in zip(values,d['row_keys']):
                slack=radius-abs(value)
                if slack<0 or slack*slack<d['sample_count']*eta[axis]**2:
                    raise ValueError('Original RMS ball does not justify selected-row extension cap')
        rows=tuple((r['beta'],r['matrix']) for r in d['row_bindings'])
        proof=enclose_rms_program(compiled['source']['dag'],box,targets,rows,d['row_keys'],d['affine_bounds'],
                    sample_count=d['sample_count'],axis_rms=eta,axis_weights=axis_weights,ridge=ridge,
                    mu_plus=mu_plus,mu_minus=mu_minus,compiled=compiled['program'],bits=bits,
                    max_nodes=max_nodes,max_operations=max_operations,max_rational_bits=max_rational_bits,
                    max_collection_terms=max_collection_terms,max_collection_operations=max_collection_operations)
        if proof['status']!='ready':raise ArithmeticError(proof['reason'])
        if _fingerprint(graph)!=d['source_fingerprint']:raise ValueError('Source mutated during enclosure')
        return dict(fail,status='ready',compiled=compiled,proof=proof,inputs=box,
                    source_binding_verified=True,data_cap_verified=data_radius is not None,
                    actual_optical_exclusion_proved=proof['excluded'],
                    exclusion_scope='transmitted source solutions in declared nonlinear box at selected original rows and original separate-axis RMS budgets')
    except (ValueError,TypeError,KeyError,IndexError,AttributeError,ArithmeticError) as error:
        fail['reason']=str(error);return fail


def verify_optical_rms_certificate(graph,inputs,targets,proof,*,axis_rms,row_keys=None,data_radius=None,
                        axis_weights=(F(1,2),F(1,2)),ridge=F(1,1024),mu_plus=(0,0,0,0),mu_minus=(0,0,0,0)):
    """Future numerical replay, never executed on an optical source by these controls."""
    try:
        fresh=certify_optical_rms(graph,inputs,targets,axis_rms=axis_rms,row_keys=row_keys,
                    data_radius=data_radius,axis_weights=axis_weights,ridge=ridge,
                    mu_plus=mu_plus,mu_minus=mu_minus,compiled=proof['compiled'],
                    **proof['proof']['enclosure_settings'])
        return fresh['status']=='ready' and fresh==proof and _digest(fresh)==_digest(proof)
    except (ValueError,TypeError,KeyError,IndexError,AttributeError,ArithmeticError):return False
