"""Ridge-free moving residual-dual certificates for the shared affine cube.

Only generic numerical data may be evaluated in this work. Actual optical
compilation keeps all targets/noise formal and preserves source domains.
"""
from fractions import Fraction as F
from . import affine_rms_source_v23_2026_09_27 as old
from . import center_expression_arithmetic_2026_09_27 as ar
from . import cofactor_expression_2026_09_27 as poly
from .affine_corner_minorant_v14_2026_09_27 import _Builder,_digest
from .partial_generator_catalog_v14_2026_09_27 import _q

SCHEMA='risley.rms_tangent.v24'
GROUPED=SCHEMA+':grouped_surplus'
COLLECTED=SCHEMA+':collected_surplus'
INTERCEPT=SCHEMA+':intercept'
GRADIENT=tuple(SCHEMA+':gradient:'+str(j) for j in range(4))
COLLECTED_INTERCEPT=SCHEMA+':collected_intercept'
COLLECTED_GRADIENT=tuple(SCHEMA+':collected_gradient:'+str(j) for j in range(4))
TARGET_PREFIX=SCHEMA+':target:'
NOISE_NAMES=(SCHEMA+':eta_x',SCHEMA+':eta_y')


def _choices(weights,anchor):
    w=tuple(map(_q,weights));x=tuple(map(_q,anchor))
    if len(w)!=2 or min(w)<0 or sum(w)!=1:
        raise ValueError('Exact nonnegative axis weights summing to one required')
    if len(x)!=4 or any(abs(v)>1 for v in x):
        raise ValueError('Four exact normalized anchor coordinates in the cube required')
    return w,x


def compile_tangent_program(source,row_outputs,row_keys,affine_box,*,sample_count,
        axis_weights=(F(1,2),F(1,2)),anchor=(0,0,0,0),max_nodes=400000,
        max_terms=2048,max_source_terms=256,max_polynomial_operations=500000,
        max_rational_bits=32768,max_degree=64):
    """Collect the intercept AND gradients before absolute values; no data yet.

    Failed collection retains the complete grouped program. No term is dropped.
    Unused/canceled source operation domains remain an unchanged prefix.
    """
    result=dict(schema=SCHEMA+'.program',status='unresolved',reason=None,dag=None,
        source_binding_verified=False,physical_existence_proved=False,
        actual_optical_exclusion_proved=False)
    try:
        source,rows,keys,box=old._context(source,row_outputs,row_keys,affine_box,sample_count)
        w,x0=_choices(axis_weights,anchor)
        settings=poly._settings(max_nodes,max_terms,max_source_terms,max_polynomial_operations,max_rational_bits,max_degree)
        names=tuple(TARGET_PREFIX+str(k)+':'+str(a) for k,a in keys)
        reserved=(GROUPED,COLLECTED,INTERCEPT,COLLECTED_INTERCEPT)+GRADIENT+COLLECTED_GRADIENT
        if set(names+NOISE_NAMES)&set(source.input_names) or set(reserved)&set(dict(source.outputs)):
            raise ValueError('Reserved tangent name collision')
        b=_Builder(source,max_nodes);zero=b.constant(0)
        out={name:ar.Expr(b,i) for name,i in source.outputs}
        y=tuple(b.input(n) for n in names);eta=tuple(b.input(n) for n in NOISE_NAMES)
        mid=tuple((lo+hi)/2 for lo,hi in box);rad=tuple((hi-lo)/2 for lo,hi in box)
        intercept=zero;gradient=[zero]*4
        for (beta,cols),key,target in zip(rows,keys,y):
            A=tuple(out[n] for n in cols);C=tuple(v*r for v,r in zip(A,rad))
            rhs=target-out[beta]-sum((a*m for a,m in zip(A,mid)),zero)
            at=sum((a*x for a,x in zip(C,x0)),zero)
            residual=at-rhs
            intercept=intercept+w[key[1]]*(rhs.square()-at.square())
            gradient=[g+2*w[key[1]]*a*residual for g,a in zip(gradient,C)]
        budget=sample_count*sum((weight*e.square() for weight,e in zip(w,eta)),zero)
        surplus=intercept-budget-sum((b.maximum(g,-g) for g in gradient),zero)
        out.update(zip(GRADIENT,gradient));out[INTERCEPT]=intercept;out[GROUPED]=surplus
        raw=b.freeze(out);dag=raw;collection_status='unresolved';reason='collection disabled'
        metadata=None;fallbacks=();operations=0
        if max_terms:
            engine=poly._PolynomialEngine(settings)
            try:
                indices=(intercept.index,)+tuple(g.index for g in gradient)
                cache=engine.source_polynomials(raw.nodes,indices)
                emit=poly._Emitter(raw.nodes,settings)
                new=tuple(emit.polynomial(cache[i]) for i in indices)
                support=emit.constant(0)
                for g in new[1:]:
                    support=emit.add(support,emit.put('maximum',(g,emit.neg(g))))
                total=emit.add(emit.add(new[0],emit.neg(budget.index)),emit.neg(support))
                outputs=raw.outputs+((COLLECTED_INTERCEPT,new[0]),)+tuple(zip(COLLECTED_GRADIENT,new[1:]))+((COLLECTED,total),)
                dag=ar._normalize_dag(ar.ExpressionDAG(tuple(emit.nodes),raw.input_names,outputs))
                metadata=tuple(tuple(sorted(cache[i].items())) for i in indices)
                collection_status='ready';reason=None
            except poly._Limit as error:
                reason=str(error)
            fallbacks=tuple(engine.fallbacks);operations=engine.operations
        context=dict(source_dag_fingerprint=ar.dag_fingerprint(source),row_outputs=rows,row_keys=keys,
            affine_box=box,midpoint=mid,radius=rad,sample_count=sample_count,axis_weights=w,anchor=x0,
            formal_target_names=names,formal_noise_names=NOISE_NAMES,formal_data=True,
            original_prefix_nodes=len(source.nodes),one_original_separate_axis_RMS_budget=True,
            rank_assumption=False,ridge_used=False,source_binding_verified=False)
        result.update(status='ready',dag=dag,context=context,settings=settings,
            grouped_dag=raw,collection_status=collection_status,collection_reason=reason,
            collected_polynomials=metadata,source_atom_fallbacks=fallbacks,polynomial_operations=operations,
            surplus_names=(GROUPED,COLLECTED) if collection_status=='ready' else (GROUPED,),
            node_count=len(dag.nodes),fingerprint=_digest(context))
    except (ValueError,TypeError,KeyError,IndexError,AttributeError,ArithmeticError,poly._Limit) as error:
        result['reason']=str(error)
    return result


def verify_tangent_program(source,program,row_outputs,row_keys,affine_box,*,sample_count,
        axis_weights=(F(1,2),F(1,2)),anchor=(0,0,0,0)):
    try:
        fresh=compile_tangent_program(source,row_outputs,row_keys,affine_box,sample_count=sample_count,
            axis_weights=axis_weights,anchor=anchor,**program['settings'])
        return fresh['status']=='ready' and _digest(fresh)==_digest(program)
    except (ValueError,TypeError,KeyError,IndexError,AttributeError,ArithmeticError):return False


def enclose_tangent_program(source,inputs,targets,row_outputs,row_keys,affine_box,*,sample_count,
        axis_rms,axis_weights=(F(1,2),F(1,2)),anchor=(0,0,0,0),compiled=None,
        bits=128,max_nodes=400000,max_operations=2000000,max_terms=2048,max_source_terms=256,
        max_polynomial_operations=500000,max_rational_bits=32768,max_degree=64):
    """Generic whole-cell gate. No optical numerical execution in v24 controls."""
    fail=dict(status='unresolved',reason=None,excluded=False,source_binding_verified=False,
              physical_existence_proved=False,actual_optical_exclusion_proved=False)
    try:
        settings=dict(max_nodes=max_nodes,max_terms=max_terms,max_source_terms=max_source_terms,
            max_polynomial_operations=max_polynomial_operations,max_rational_bits=max_rational_bits,max_degree=max_degree)
        if compiled is None:compiled=compile_tangent_program(source,row_outputs,row_keys,affine_box,
            sample_count=sample_count,axis_weights=axis_weights,anchor=anchor,**settings)
        if not verify_tangent_program(source,compiled,row_outputs,row_keys,affine_box,
                sample_count=sample_count,axis_weights=axis_weights,anchor=anchor):
            raise ValueError('Actual tangent source failed replay')
        if _digest(compiled['settings'])!=_digest(settings):raise ValueError('Caller compilation settings differ')
        if type(inputs) is not dict or set(inputs)!=set(source.input_names):raise ValueError('Complete source input map required')
        target,eta=old._data(compiled['context'],targets,axis_rms)
        actual=dict(inputs);actual.update(zip(compiled['context']['formal_target_names'],target));actual.update(zip(NOISE_NAMES,eta))
        value=ar.evaluate_dag(compiled['dag'],actual,bits=bits,max_nodes=max_nodes,
            max_operations=max_operations,max_rational_bits=max_rational_bits,include_trace=False)
        if value['status']!='ready':raise ArithmeticError(value['reason'])
        intervals=tuple(value['output_intervals'][name] for name in compiled['surplus_names'])
        interval=(max(a for a,b in intervals),min(b for a,b in intervals))
        if interval[0]>interval[1]:raise ArithmeticError('Equivalent expression intervals disagree')
        return dict(fail,status='ready',compiled=compiled,evaluation=value,surplus_interval=interval,
            excluded=interval[0]>0,inputs=dict(inputs),targets=tuple(zip(compiled['context']['row_keys'],target)),
            axis_rms=eta,original_sample_count=sample_count,whole_nonlinear_cell_enclosed=True,
            enclosure_settings=dict(settings,bits=bits,max_operations=max_operations))
    except (ValueError,TypeError,KeyError,IndexError,AttributeError,ArithmeticError) as error:
        fail['reason']=str(error);return fail


def verify_tangent_enclosure(source,inputs,targets,proof,row_outputs,row_keys,affine_box,*,sample_count,
        axis_rms,axis_weights=(F(1,2),F(1,2)),anchor=(0,0,0,0)):
    try:
        fresh=enclose_tangent_program(source,inputs,targets,row_outputs,row_keys,affine_box,
            sample_count=sample_count,axis_rms=axis_rms,axis_weights=axis_weights,anchor=anchor,
            compiled=proof['compiled'],**proof['enclosure_settings'])
        return fresh['status']=='ready' and _digest(fresh)==_digest(proof)
    except (ValueError,TypeError,KeyError,IndexError,AttributeError,ArithmeticError):return False


def compile_optical_tangent(graph,*,row_keys=None,data_radius=None,axis_weights=(F(1,2),F(1,2)),
        anchor=(0,0,0,0),max_nodes=400000,max_terms=2048,max_source_terms=256,
        max_polynomial_operations=500000,max_rational_bits=32768,max_degree=64):
    """Original-source reconstruction only; target/noise inputs remain formal."""
    out=dict(schema=SCHEMA+'.optical',status='unresolved',reason=None,program=None,
        physical_existence_proved=False,actual_optical_exclusion_proved=False,
        optical_numerical_evaluations=0,observations_instantiated=0)
    try:
        settings=dict(max_nodes=max_nodes,max_terms=max_terms,max_source_terms=max_source_terms,
            max_polynomial_operations=max_polynomial_operations,max_rational_bits=max_rational_bits,max_degree=max_degree)
        source=old.extension.compile_center_extension(graph,row_keys=row_keys,data_radius=data_radius,max_nodes=max_nodes)
        if source['status']!='ready':raise ValueError('source:'+source['reason'])
        d=source['declaration'];rows=tuple((r['beta'],r['matrix']) for r in d['row_bindings'])
        program=compile_tangent_program(source['dag'],rows,d['row_keys'],d['affine_bounds'],
            sample_count=d['sample_count'],axis_weights=axis_weights,anchor=anchor,**settings)
        if program['status']!='ready':raise ValueError('program:'+program['reason'])
        w,x0=_choices(axis_weights,anchor)
        declaration=dict(d,axis_weights=w,anchor=x0,full_native_affine_box_retained=True,
            all18_parameters_retained=True,original_RMS_budget_retained=True,
            formal_target_names=program['context']['formal_target_names'],formal_noise_names=NOISE_NAMES,
            source_binding_verified=True,data_cap_verified=False,physical_existence_proved=False,
            fixed_anchor_does_not_freeze_residual_dual=True,ridge_used=False,rank_assumption=False)
        if old._fingerprint(graph)!=d['source_fingerprint']:raise ValueError('Source changed during compilation')
        out.update(status='ready',source=source,program=program,declaration=declaration,
                   settings=settings,fingerprint=_digest(declaration))
    except (ValueError,TypeError,KeyError,IndexError,AttributeError,ArithmeticError) as error:out['reason']=str(error)
    return out


def verify_optical_tangent(graph,compiled,*,row_keys=None,data_radius=None,
        axis_weights=(F(1,2),F(1,2)),anchor=(0,0,0,0)):
    try:
        fresh=compile_optical_tangent(graph,row_keys=row_keys,data_radius=data_radius,
            axis_weights=axis_weights,anchor=anchor,**compiled['settings'])
        return fresh['status']=='ready' and _digest(fresh)==_digest(compiled)
    except (ValueError,TypeError,KeyError,IndexError,AttributeError,ArithmeticError):return False


def certify_optical_tangent(graph,inputs,targets,*,axis_rms,row_keys=None,data_radius=None,
        axis_weights=(F(1,2),F(1,2)),anchor=(0,0,0,0),compiled=None,bits=128,max_operations=2000000,
        max_nodes=400000,max_terms=2048,max_source_terms=256,max_polynomial_operations=500000,
        max_rational_bits=32768,max_degree=64):
    """Future optical numerical entrypoint: unexecuted in this work."""
    fail=dict(status='unresolved',reason=None,actual_optical_exclusion_proved=False,physical_existence_proved=False)
    try:
        settings=dict(max_nodes=max_nodes,max_terms=max_terms,max_source_terms=max_source_terms,
            max_polynomial_operations=max_polynomial_operations,max_rational_bits=max_rational_bits,max_degree=max_degree)
        if compiled is None:compiled=compile_optical_tangent(graph,row_keys=row_keys,data_radius=data_radius,
            axis_weights=axis_weights,anchor=anchor,**settings)
        if not verify_optical_tangent(graph,compiled,row_keys=row_keys,data_radius=data_radius,
                axis_weights=axis_weights,anchor=anchor):raise ValueError('Actual optical tangent failed replay')
        if _digest(settings)!=_digest(compiled['settings']):raise ValueError('Caller source settings differ')
        d=compiled['declaration'];box=old.extension._inputs(compiled['source'],inputs)
        values,eta=old._data(compiled['program']['context'],targets,axis_rms)
        if data_radius is not None:
            radius=old._q(data_radius)
            for value,(_,axis) in zip(values,d['row_keys']):
                slack=radius-abs(value)
                if slack<0 or slack*slack<d['sample_count']*eta[axis]**2:
                    raise ValueError('Original RMS ball does not imply the extension amplitude cap')
        rows=tuple((r['beta'],r['matrix']) for r in d['row_bindings'])
        proof=enclose_tangent_program(compiled['source']['dag'],box,targets,rows,d['row_keys'],d['affine_bounds'],
            sample_count=d['sample_count'],axis_rms=eta,axis_weights=axis_weights,anchor=anchor,
            compiled=compiled['program'],bits=bits,max_operations=max_operations,**settings)
        if proof['status']!='ready':raise ArithmeticError(proof['reason'])
        if old._fingerprint(graph)!=d['source_fingerprint']:raise ValueError('Source changed during enclosure')
        return dict(fail,status='ready',compiled=compiled,proof=proof,inputs=box,
            source_binding_verified=True,data_cap_verified=data_radius is not None,
            actual_optical_exclusion_proved=proof['excluded'],
            exclusion_scope='transmitted source solutions in declared cell and original separate-axis RMS budgets')
    except (ValueError,TypeError,KeyError,IndexError,AttributeError,ArithmeticError) as error:
        fail['reason']=str(error);return fail


def verify_optical_tangent_certificate(graph,inputs,targets,proof,*,axis_rms,row_keys=None,data_radius=None,
        axis_weights=(F(1,2),F(1,2)),anchor=(0,0,0,0)):
    try:
        fresh=certify_optical_tangent(graph,inputs,targets,axis_rms=axis_rms,row_keys=row_keys,
            data_radius=data_radius,axis_weights=axis_weights,anchor=anchor,compiled=proof['compiled'],
            **proof['proof']['enclosure_settings'])
        return fresh['status']=='ready' and _digest(fresh)==_digest(proof)
    except (ValueError,TypeError,KeyError,IndexError,AttributeError,ArithmeticError):return False
