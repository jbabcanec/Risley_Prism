"""Whole-source curvature and stationarity-defect RMS certificates.

Optical construction is symbolic only in the accompanying controls. A
positive curvature floor is a verified whole-cell obligation, never a
rank assumption obtained from a proposed center or source compilation.
"""
from fractions import Fraction as F
from itertools import product

from . import affine_rms_source_v23_2026_09_27 as prior
from . import center_expression_arithmetic_2026_09_27 as arithmetic
from . import center_extension_compiler_2026_09_27 as extension
from . import cofactor_expression_2026_09_27 as collection
from .affine_corner_minorant_v14_2026_09_27 import _Builder, _digest
from .output_transmission_margins_2026_09_27 import _fingerprint

SCHEMA='risley.rms_curvature_source.v24'
SURPLUS=SCHEMA+':surplus'
FLOORS=tuple(SCHEMA+':floor:'+str(j)+':'+str(k) for j in range(4) for k in range(8))
IDENTITY=tuple(tuple(F(i==j) for j in range(4)) for i in range(4))
TARGET_PREFIX=SCHEMA+':target:'
NOISE_NAMES=(SCHEMA+':eta_x',SCHEMA+':eta_y')
ERRORS=(ValueError,TypeError,KeyError,IndexError,AttributeError,ArithmeticError)


def _settings(axis_weights,anchor,preconditioner,curvature,mu_plus,mu_minus):
    weights,_,plus,minus=prior._settings(axis_weights,1,mu_plus,mu_minus)
    x=tuple(prior._q(v) for v in anchor)
    if len(x)!=4 or any(abs(v)>1 for v in x):raise ValueError('Four normalized cube anchor coordinates required')
    S=tuple(tuple(prior._q(v) for v in row) for row in preconditioner)
    if len(S)!=4 or any(len(row)!=4 for row in S):raise ValueError('Four by four rational preconditioner required')
    # Exact elimination tests invertibility only; no floating rank threshold.
    matrix=[list(row) for row in S]
    for j in range(4):
        pivot=next((k for k in range(j,4) if matrix[k][j]),None)
        if pivot is None:raise ValueError('Preconditioner must be invertible')
        matrix[j],matrix[pivot]=matrix[pivot],matrix[j]
        for k in range(j+1,4):
            factor=matrix[k][j]/matrix[j][j]
            matrix[k]=[a-factor*b for a,b in zip(matrix[k],matrix[j])]
    m=prior._q(curvature)
    if m<=0:raise ValueError('Strictly positive proposed curvature floor required')
    return weights,x,S,m,plus,minus


def compile_curvature_program(source,row_outputs,row_keys,affine_box,*,sample_count,
        axis_weights=(F(1,2),F(1,2)),anchor=(0,0,0,0),preconditioner=IDENTITY,
        curvature=F(1,1024),mu_plus=(0,0,0,0),mu_minus=(0,0,0,0),max_nodes=400000):
    out=dict(schema=SCHEMA+'.program',status='unresolved',reason=None,dag=None,
             source_binding_verified=False,curvature_verified=False,
             physical_existence_proved=False,actual_optical_exclusion_proved=False)
    try:
        if type(max_nodes) is not int or max_nodes<0:raise ValueError('Nonnegative node cap required')
        source,rows,keys,box=prior._context(source,row_outputs,row_keys,affine_box,sample_count)
        weights,x,S,m,plus,minus=_settings(axis_weights,anchor,preconditioner,curvature,mu_plus,mu_minus)
        names=tuple(TARGET_PREFIX+str(k)+':'+str(a) for k,a in keys)
        if set(names+NOISE_NAMES)&set(source.input_names):raise ValueError('Reserved formal data inputs collide')
        if set(FLOORS+(SURPLUS,))&set(dict(source.outputs)):raise ValueError('Reserved output names collide')
        builder=_Builder(source,max_nodes);zero=builder.constant(0)
        outputs={name:arithmetic.Expr(builder,j) for name,j in source.outputs}
        targets=tuple(builder.input(name) for name in names)
        noises=tuple(builder.input(name) for name in NOISE_NAMES)
        midpoint=tuple((lo+hi)/2 for lo,hi in box);radius=tuple((hi-lo)/2 for lo,hi in box)
        C=[];residual=[]
        for (beta,coeffs),target in zip(rows,targets):
            a=tuple(outputs[n] for n in coeffs)
            row=tuple(value*r for value,r in zip(a,radius));C.append(row)
            b=target-outputs[beta]-sum((value*v for value,v in zip(a,midpoint)),zero)
            residual.append(sum((value*v for value,v in zip(row,x)),zero)-b)
        D=tuple(tuple(sum((row[k]*S[k][j] for k in range(4)),zero) for j in range(4)) for row in C)
        E=tuple(tuple(sum((weights[key[1]]*row[j]*row[k] for row,key in zip(D,keys)),zero)
                      for k in range(4)) for j in range(4))
        defect=tuple(-sum((weights[key[1]]*row[j]*r for row,r,key in zip(C,residual,keys)),zero)
                     +(minus[j]-plus[j])/2 for j in range(4))
        transformed=tuple(sum((S[j][k]*defect[j] for j in range(4)),zero) for k in range(4))
        objective=sum((weights[key[1]]*r.square() for r,key in zip(residual,keys)),zero)
        box_term=sum(plus[j]*(x[j]-1)+minus[j]*(-x[j]-1) for j in range(4))
        budget=sample_count*sum((w*eta.square() for w,eta in zip(weights,noises)),zero)
        outputs[SURPLUS]=m*(objective+box_term-budget)-sum((v.square() for v in transformed),zero)
        for j in range(4):
            others=tuple(k for k in range(4) if k!=j)
            for k,signs in enumerate(product((-1,1),repeat=3)):
                outputs[FLOORS[j*8+k]]=E[j][j]-sum((sign*E[j][a] for sign,a in zip(signs,others)),zero)-m
        dag=builder.freeze(outputs)
        context=dict(row_outputs=rows,row_keys=keys,sample_count=sample_count,affine_box=box,
            midpoint=midpoint,radius=radius,axis_weights=weights,anchor=x,preconditioner=S,curvature=m,
            mu_plus=plus,mu_minus=minus,box_lagrangian_at_anchor=box_term,
            formal_target_names=names,formal_noise_names=NOISE_NAMES,formal_data=True,
            one_original_separate_axis_RMS_budget=True,source_dag_fingerprint=arithmetic.dag_fingerprint(source),
            original_prefix_nodes=len(source.nodes),floor_names=FLOORS,surplus_name=SURPLUS,
            all32_floor_guards_required=True,curvature_verified=False,ridge=F(0),
            scalar_surplus_coefficient_degree=4,source_binding_verified=False,physical_existence_proved=False)
        out.update(status='ready',dag=dag,context=context,node_count=len(dag.nodes),
                   settings=dict(max_nodes=max_nodes),fingerprint=_digest(context))
    except ERRORS as error:out['reason']=str(error)
    return out


def verify_curvature_program(source,program,row_outputs,row_keys,affine_box,*,sample_count,
        axis_weights=(F(1,2),F(1,2)),anchor=(0,0,0,0),preconditioner=IDENTITY,
        curvature=F(1,1024),mu_plus=(0,0,0,0),mu_minus=(0,0,0,0)):
    try:
        fresh=compile_curvature_program(source,row_outputs,row_keys,affine_box,sample_count=sample_count,
            axis_weights=axis_weights,anchor=anchor,preconditioner=preconditioner,curvature=curvature,
            mu_plus=mu_plus,mu_minus=mu_minus,**program['settings'])
        return fresh['status']=='ready' and fresh==program and _digest(fresh)==_digest(program)
    except ERRORS:return False


def _collect_many(dag,names,*,max_nodes,max_collection_terms,max_collection_operations,max_rational_bits):
    """Transactional exact collection of all guards and surplus, shared source atoms."""
    result=dict(status='disabled',reason=None,dag=dag,outputs=(),polynomials=None)
    if not max_collection_terms:return result
    settings=collection._settings(max_nodes,max_collection_terms,max_collection_terms,
        max_collection_operations,max_rational_bits,64)
    engine=collection._PolynomialEngine(settings)
    try:
        indices=tuple(dict(dag.outputs)[n] for n in names)
        cache=engine.source_polynomials(dag.nodes,indices)
        emit=collection._Emitter(dag.nodes,settings)
        pairs=tuple((name,name+':collected',emit.polynomial(cache[index])) for name,index in zip(names,indices))
        fresh=arithmetic._normalize_dag(arithmetic.ExpressionDAG(tuple(emit.nodes),dag.input_names,
            dag.outputs+tuple((name,index) for _,name,index in pairs)))
        result.update(status='ready',dag=fresh,outputs=tuple((a,b) for a,b,_ in pairs),
            polynomials=tuple((name,tuple(sorted(cache[index].items()))) for name,index in zip(names,indices)))
    except collection._Limit as error:
        result.update(status='fallback',reason=str(error))
    result.update(polynomial_operations=engine.operations,source_atom_fallbacks=tuple(engine.fallbacks))
    return result


def enclose_curvature_program(source,inputs,targets,row_outputs,row_keys,affine_box,*,sample_count,axis_rms,
        axis_weights=(F(1,2),F(1,2)),anchor=(0,0,0,0),preconditioner=IDENTITY,
        curvature=F(1,1024),mu_plus=(0,0,0,0),mu_minus=(0,0,0,0),compiled=None,
        bits=128,max_nodes=400000,max_operations=2000000,max_rational_bits=32768,
        max_collection_terms=256,max_collection_operations=200000):
    """Numerical generic enclosure. Optical controls never execute this API."""
    fail=dict(status='unresolved',reason=None,excluded=False,curvature_verified=False,
        source_binding_verified=False,physical_existence_proved=False,actual_optical_exclusion_proved=False)
    try:
        if compiled is None:compiled=compile_curvature_program(source,row_outputs,row_keys,affine_box,
            sample_count=sample_count,axis_weights=axis_weights,anchor=anchor,preconditioner=preconditioner,
            curvature=curvature,mu_plus=mu_plus,mu_minus=mu_minus,max_nodes=max_nodes)
        if not verify_curvature_program(source,compiled,row_outputs,row_keys,affine_box,sample_count=sample_count,
            axis_weights=axis_weights,anchor=anchor,preconditioner=preconditioner,curvature=curvature,
            mu_plus=mu_plus,mu_minus=mu_minus):raise ValueError('Curvature program failed fresh reconstruction')
        if type(inputs) is not dict or set(inputs)!=set(source.input_names):raise ValueError('Complete source input map required')
        target,eta=prior._data(compiled['context'],targets,axis_rms)
        actual=dict(inputs);actual.update(zip(compiled['context']['formal_target_names'],target));actual.update(zip(NOISE_NAMES,eta))
        if any(type(v) is not int or v<0 for v in (max_collection_terms,max_collection_operations)):
            raise ValueError('Nonnegative exact collection limits required')
        extra=_collect_many(compiled['dag'],FLOORS+(SURPLUS,),max_nodes=max_nodes,
            max_collection_terms=max_collection_terms,max_collection_operations=max_collection_operations,max_rational_bits=max_rational_bits)
        evaluation=arithmetic.evaluate_dag(extra['dag'],actual,bits=bits,max_nodes=max_nodes,
            max_operations=max_operations,max_rational_bits=max_rational_bits,include_trace=False)
        if evaluation['status']!='ready':raise ArithmeticError(evaluation['reason'])
        alternate=dict(extra['outputs']);enclosures={}
        for name in FLOORS+(SURPLUS,):
            intervals=[evaluation['output_intervals'][name]]
            if name in alternate:intervals.append(evaluation['output_intervals'][alternate[name]])
            bounds=(max(v[0] for v in intervals),min(v[1] for v in intervals))
            if bounds[0]>bounds[1]:raise ArithmeticError('Inconsistent same-expression enclosures')
            enclosures[name]=bounds
        proved=all(enclosures[name][0]>=0 for name in FLOORS)
        return dict(fail,status='ready',compiled=compiled,evaluation=evaluation,collection=extra,
            output_intervals=enclosures,curvature_verified=proved,excluded=proved and enclosures[SURPLUS][0]>0,
            enclosure_settings=dict(bits=bits,max_nodes=max_nodes,max_operations=max_operations,
                max_rational_bits=max_rational_bits,max_collection_terms=max_collection_terms,
                max_collection_operations=max_collection_operations),inputs=dict(inputs),
            targets=tuple(zip(compiled['context']['row_keys'],target)),axis_rms=eta,
            original_sample_count=sample_count,whole_nonlinear_cell_enclosed=True)
    except ERRORS as error:fail['reason']=str(error);return fail


def verify_curvature_enclosure(source,inputs,targets,proof,row_outputs,row_keys,affine_box,*,sample_count,axis_rms,
        axis_weights=(F(1,2),F(1,2)),anchor=(0,0,0,0),preconditioner=IDENTITY,
        curvature=F(1,1024),mu_plus=(0,0,0,0),mu_minus=(0,0,0,0)):
    try:
        fresh=enclose_curvature_program(source,inputs,targets,row_outputs,row_keys,affine_box,
            sample_count=sample_count,axis_rms=axis_rms,axis_weights=axis_weights,anchor=anchor,
            preconditioner=preconditioner,curvature=curvature,mu_plus=mu_plus,mu_minus=mu_minus,
            compiled=proof['compiled'],**proof['enclosure_settings'])
        return fresh['status']=='ready' and fresh==proof and _digest(fresh)==_digest(proof)
    except ERRORS:return False


def compile_optical_curvature(graph,*,row_keys=None,data_radius=None,axis_weights=(F(1,2),F(1,2)),
        anchor=(0,0,0,0),preconditioner=IDENTITY,curvature=F(1,1024),
        mu_plus=(0,0,0,0),mu_minus=(0,0,0,0),max_nodes=400000):
    """Source-authenticated symbolic construction with uninstantiated optical data."""
    out=dict(schema=SCHEMA+'.optical',status='unresolved',reason=None,program=None,
        physical_existence_proved=False,actual_optical_exclusion_proved=False,
        curvature_verified=False,optical_numerical_evaluations=0,observations_instantiated=0)
    try:
        source=extension.compile_center_extension(graph,row_keys=row_keys,data_radius=data_radius,max_nodes=max_nodes)
        if source['status']!='ready':raise ValueError('source:'+source['reason'])
        d=source['declaration'];rows=tuple((r['beta'],r['matrix']) for r in d['row_bindings'])
        p=compile_curvature_program(source['dag'],rows,d['row_keys'],d['affine_bounds'],sample_count=d['sample_count'],
            axis_weights=axis_weights,anchor=anchor,preconditioner=preconditioner,curvature=curvature,
            mu_plus=mu_plus,mu_minus=mu_minus,max_nodes=max_nodes)
        if p['status']!='ready':raise ValueError('program:'+p['reason'])
        declaration=dict(d,all18_parameters_retained=True,full_native_affine_box_retained=True,
            source_binding_verified=True,curvature_verified=False,data_cap_verified=False,
            original_RMS_budget_retained=True,formal_data=True,physical_existence_proved=False,
            proposal={key:p['context'][key] for key in ('axis_weights','anchor','preconditioner','curvature','mu_plus','mu_minus')},
            formal_target_names=p['context']['formal_target_names'],formal_noise_names=NOISE_NAMES)
        if _fingerprint(graph)!=d['source_fingerprint']:raise ValueError('Source mutated during compilation')
        out.update(status='ready',source=source,program=p,declaration=declaration,
            settings=dict(max_nodes=max_nodes),fingerprint=_digest(declaration))
    except ERRORS as error:out['reason']=str(error)
    return out


def verify_optical_curvature(graph,compiled,*,row_keys=None,data_radius=None,axis_weights=(F(1,2),F(1,2)),
        anchor=(0,0,0,0),preconditioner=IDENTITY,curvature=F(1,1024),mu_plus=(0,0,0,0),mu_minus=(0,0,0,0)):
    try:
        fresh=compile_optical_curvature(graph,row_keys=row_keys,data_radius=data_radius,
            axis_weights=axis_weights,anchor=anchor,preconditioner=preconditioner,curvature=curvature,
            mu_plus=mu_plus,mu_minus=mu_minus,**compiled['settings'])
        return fresh['status']=='ready' and fresh==compiled and _digest(fresh)==_digest(compiled)
    except ERRORS:return False


def certify_optical_curvature(graph,inputs,targets,*,axis_rms,row_keys=None,data_radius=None,
        axis_weights=(F(1,2),F(1,2)),anchor=(0,0,0,0),preconditioner=IDENTITY,
        curvature=F(1,1024),mu_plus=(0,0,0,0),mu_minus=(0,0,0,0),compiled=None,
        bits=128,max_nodes=400000,max_operations=2000000,max_rational_bits=32768,
        max_collection_terms=256,max_collection_operations=200000):
    """Future optical numeric API; never run by v24 optical controls."""
    fail=dict(status='unresolved',reason=None,curvature_verified=False,
        actual_optical_exclusion_proved=False,physical_existence_proved=False)
    try:
        if compiled is None:compiled=compile_optical_curvature(graph,row_keys=row_keys,data_radius=data_radius,
            axis_weights=axis_weights,anchor=anchor,preconditioner=preconditioner,curvature=curvature,
            mu_plus=mu_plus,mu_minus=mu_minus,max_nodes=max_nodes)
        if not verify_optical_curvature(graph,compiled,row_keys=row_keys,data_radius=data_radius,
            axis_weights=axis_weights,anchor=anchor,preconditioner=preconditioner,curvature=curvature,
            mu_plus=mu_plus,mu_minus=mu_minus):raise ValueError('Actual source failed fresh replay')
        d=compiled['declaration'];box=extension._inputs(compiled['source'],inputs)
        values,eta=prior._data(compiled['program']['context'],targets,axis_rms)
        if data_radius is not None:
            radius=prior._q(data_radius)
            for value,(_,axis) in zip(values,d['row_keys']):
                slack=radius-abs(value)
                if slack<0 or slack*slack<d['sample_count']*eta[axis]**2:
                    raise ValueError('Original RMS ball does not justify source extension cap')
        rows=tuple((r['beta'],r['matrix']) for r in d['row_bindings'])
        proof=enclose_curvature_program(compiled['source']['dag'],box,targets,rows,d['row_keys'],d['affine_bounds'],
            sample_count=d['sample_count'],axis_rms=eta,axis_weights=axis_weights,anchor=anchor,
            preconditioner=preconditioner,curvature=curvature,mu_plus=mu_plus,mu_minus=mu_minus,
            compiled=compiled['program'],bits=bits,max_nodes=max_nodes,max_operations=max_operations,
            max_rational_bits=max_rational_bits,max_collection_terms=max_collection_terms,
            max_collection_operations=max_collection_operations)
        if proof['status']!='ready':raise ArithmeticError(proof['reason'])
        if _fingerprint(graph)!=d['source_fingerprint']:raise ValueError('Source mutated during enclosure')
        return dict(fail,status='ready',compiled=compiled,proof=proof,inputs=box,
            source_binding_verified=True,data_cap_verified=data_radius is not None,
            curvature_verified=proof['curvature_verified'],actual_optical_exclusion_proved=proof['excluded'],
            exclusion_scope='transmitted original-source systems in the declared nonlinear box with original separate-axis RMS budgets')
    except ERRORS as error:fail['reason']=str(error);return fail


def verify_optical_curvature_certificate(graph,inputs,targets,proof,*,axis_rms,row_keys=None,data_radius=None,
        axis_weights=(F(1,2),F(1,2)),anchor=(0,0,0,0),preconditioner=IDENTITY,
        curvature=F(1,1024),mu_plus=(0,0,0,0),mu_minus=(0,0,0,0)):
    try:
        fresh=certify_optical_curvature(graph,inputs,targets,axis_rms=axis_rms,row_keys=row_keys,data_radius=data_radius,
            axis_weights=axis_weights,anchor=anchor,preconditioner=preconditioner,curvature=curvature,
            mu_plus=mu_plus,mu_minus=mu_minus,compiled=proof['compiled'],**proof['proof']['enclosure_settings'])
        return fresh['status']=='ready' and fresh==proof and _digest(fresh)==_digest(proof)
    except ERRORS:return False
