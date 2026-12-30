"""Shared-expression support-flow bounds and actual seven-degree source binding.

Optical compilation is symbolic. Numerical source certification is a separate
entrypoint, never run by symbolic controls. Generic controls use unrelated
functions. No Fourier representation or omitted-mode allowance is used.
"""
from fractions import Fraction as F

from . import center_expression_arithmetic_2026_09_27 as arithmetic
from . import partial_inner_minorant_v13_2026_09_27 as partial
from . import affine_corner_minorant_v14_2026_09_27 as corners
from . import seven_degree_residual_minorant_v13_2026_09_27 as residual
from . import monotone_sample_transport_v16_2026_09_27 as transport
from . import cofactor_expression_2026_09_27 as collection
from .output_transmission_margins_2026_09_27 import _fingerprint

SCHEMA='risley.support_flow_source.v16'
LOWER=(F(3,400),)*3
UPPER=(F(49),F(44),F(56))
COST_OUTPUT='flow:aggregate_support'


def _flows(flows,count):
    result=[]
    for i,j,weight in flows:
        if type(i) is not int or type(j) is not int or not 0<=i<count or not 0<=j<count or i==j:
            raise ValueError('Distinct in-range exact integer flow endpoints required')
        weight=partial._q(weight)
        if weight<=0:raise ValueError('Strictly positive exact flow weights required')
        result.append((i,j,weight))
    if not result:raise ValueError('At least one positive flow edge required')
    return tuple(result)


def compile_support_flow(dag,feature_rows,flows,lower,upper,*,max_nodes=350000):
    """Compile the aggregate support cost from actual named feature outputs.

    Rows can be any generic shared-expression features. The unproved caller
    premise is that the underlying response has the declared slope box.
    """
    source=arithmetic._normalize_dag(dag)
    features=tuple(tuple(row) for row in feature_rows)
    lo=tuple(partial._q(v) for v in lower);hi=tuple(partial._q(v) for v in upper)
    outputs=dict(source.outputs)
    if not features or not lo or len(lo)!=len(hi) or any(a>b for a,b in zip(lo,hi)):
        raise ValueError('Nonempty aligned slope box and feature rows required')
    if any(len(row)!=len(lo) or any(type(name) is not str or name not in outputs for name in row) for row in features):
        raise ValueError('Each feature row must identify actual aligned source outputs')
    flow=_flows(flows,len(features))
    out=dict(schema=SCHEMA+'.compile',status='unresolved',reason=None,dag=None,
        source_dag_fingerprint=arithmetic.dag_fingerprint(source),feature_rows=features,
        flows=flow,lower=lo,upper=hi,settings=dict(max_nodes=max_nodes),
        optical_source_binding_verified=False,physical_existence_proved=False)
    try:
        if type(max_nodes) is not int or max_nodes<0:raise ValueError('Nonnegative node cap required')
        if COST_OUTPUT in outputs:raise ValueError('Reserved cost output collision')
        # Collection is optional and transactional. Original grouping stays
        # available even when exact collection expands an expression badly.
        collected={};collection_reason=None
        try:
            opts=collection._settings(max_nodes,8192,256,200000,16384,64)
            engine=collection._PolynomialEngine(opts)
            required=tuple(sorted({outputs[name] for row in features for name in row}))
            cache=engine.source_polynomials(source.nodes,required)
            emitter=collection._Emitter(source.nodes,opts)
            for i,j,weight in flow:
                for k,(ni,nj) in enumerate(zip(features[i],features[j])):
                    key=(i,j,k)
                    if key not in collected:
                        poly=engine.add(cache[outputs[ni]],engine.scale(cache[outputs[nj]],F(-1)))
                        collected[key]=emitter.polynomial(poly)
            extended=arithmetic.ExpressionDAG(tuple(emitter.nodes),source.input_names,source.outputs)
            extended=arithmetic._normalize_dag(extended)
        except (collection._Limit,ValueError,ArithmeticError) as error:
            collected={};extended=source;collection_reason=str(error)
        builder=corners._Builder(extended,max_nodes)
        total=builder.constant(0);edge_bindings=[]
        for i,j,weight in flow:
            cost=builder.constant(0);difference_nodes=[]
            for k,(name_i,name_j) in enumerate(zip(features[i],features[j])):
                if outputs[name_i]==outputs[name_j]:delta=builder.constant(0)
                else:delta=arithmetic.Expr(builder,outputs[name_i])-arithmetic.Expr(builder,outputs[name_j])
                support=builder.maximum(lo[k]*delta,hi[k]*delta)
                if (i,j,k) in collected:
                    alternative=arithmetic.Expr(builder,collected[i,j,k])
                    support=builder.minimum(support,builder.maximum(lo[k]*alternative,hi[k]*alternative))
                cost=cost+support
                difference_nodes.append(delta.index)
            total=total+weight*cost
            edge_bindings.append(dict(i=i,j=j,weight=weight,difference_nodes=tuple(difference_nodes),cost_node=cost.index))
        program=builder.freeze({COST_OUTPUT:total})
        out.update(status='ready',dag=program,node_count=len(program.nodes),
            original_prefix_retained=True,edge_bindings=tuple(edge_bindings),
            collected_differences=len(collected),collection_reason=collection_reason,
            dag_fingerprint=arithmetic.dag_fingerprint(program))
    except (ValueError,TypeError,ArithmeticError) as error:out['reason']=str(error)
    return out


def certify_support_flow(dag,inputs,feature_rows,flows,lower,upper,values,rms_error,
                         sample_count,*,max_nodes=350000,bits=128,max_operations=700000,
                         max_rational_bits=16384):
    """Generic outward aggregate cost then exact shared-RMS flow gate."""
    program=compile_support_flow(dag,feature_rows,flows,lower,upper,max_nodes=max_nodes)
    settings=dict(max_nodes=max_nodes,bits=bits,max_operations=max_operations,max_rational_bits=max_rational_bits)
    out=dict(schema=SCHEMA+'.certificate',status='unresolved',reason=program['reason'],
        program=program,settings=settings,evaluation=None,flow_certificate=None,
        optical_source_binding_verified=False,slope_premise_verified=False,
        physical_existence_proved=False)
    if program['status']!='ready':return out
    evaluation=arithmetic.evaluate_dag(program['dag'],inputs,bits=bits,max_nodes=max_nodes,
        max_operations=max_operations,max_rational_bits=max_rational_bits,include_trace=False)
    out['evaluation']=evaluation
    if evaluation['status']!='ready':out['reason']=evaluation['reason'];return out
    total_upper=evaluation['output_intervals'][COST_OUTPUT][1]
    proof=transport.aggregate_flow_noise_certificate(program['flows'],total_upper,values,rms_error,sample_count)
    out.update(status='ready',reason=None,flow_certificate=proof)
    return out


def verify_support_flow(dag,inputs,feature_rows,flows,lower,upper,values,rms_error,sample_count,certificate):
    try:
        actual=certify_support_flow(dag,inputs,feature_rows,flows,lower,upper,values,rms_error,sample_count,**certificate['settings'])
        return actual==certificate and corners._digest(actual)==corners._digest(certificate)
    except (ValueError,TypeError,KeyError,IndexError,AttributeError,ArithmeticError):return False


def compile_seven_degree_flow_source(graph,axis,flows,*,max_nodes=350000):
    """Bind a feature-only cost program to actual source rows and the clock.

    The complete optical source is reconstructed for authentication only.
    Features use x_kj=d*A_j*u_kj. The seven-degree derivative theorem
    analytically removes the remaining hardware from the support bound;
    those parameters and all restrictions remain in the caller's domain.
    No physical input or observation value is instantiated here.
    """
    out=dict(schema=SCHEMA+'.source',status='unresolved',reason=None,dag=None,
        optical_numerical_evaluations=0,observations_instantiated=0,
        physical_existence_proved=False)
    try:
        if type(axis) is not int or axis not in (0,1):raise ValueError('Actual axis0 or1 required')
        flow=_flows(flows,graph.n_samples)
        samples=tuple(sorted({i for i,j,w in flow}|{j for i,j,w in flow}))
        keys=tuple((k,axis) for k in samples)
        carrier=residual.compile_residual_minorant_source(graph,row_weights=tuple((key,F(0)) for key in keys),max_nodes=max_nodes)
        if carrier['status']!='ready':raise ValueError('Actual source replay: '+str(carrier['reason']))
        builder=residual.coefficients_source._CappedBuilder(max_nodes)
        physical={name:builder.input(name) for name in residual.NATIVE_ORDER_NAMES}
        feature_outputs={};bindings=[]
        for prism in range(1,4):
            h,p,A=physical['h'+str(prism)],physical['p'+str(prism)],physical['A'+str(prism)]
            C=(1-p.square())/(1+p.square());S=2*p/(1+p.square())
            cs=(1-h.square())/(1+h.square());sn=2*h/(1+h.square())
            amplitude=physical['d_W']*A
            for k in range(max(samples)+1):
                if k:
                    C,S=cs*C-sn*S,sn*C+cs*S
                    # These clamps equal the exact unit-rotor recurrence on
                    # all real h,p; they only limit interval overestimation.
                    C,S=builder.clip(C,-1,1),builder.clip(S,-1,1)
                if k in samples:
                    name=f'flow_feature:{k}:{axis}:{prism}'
                    value=amplitude*(C if axis==0 else S)
                    feature_outputs[name]=value
                    bindings.append(dict(sample=k,axis=axis,physical_prism=prism,
                        output_name=name,output_node=value.index))
        feature_dag=builder.freeze(feature_outputs)
        feature_rows=tuple(tuple(f'flow_feature:{k}:{axis}:{j}' for j in range(1,4)) for k in samples)
        index={k:i for i,k in enumerate(samples)}
        local_flows=tuple((index[i],index[j],w) for i,j,w in flow)
        program=compile_support_flow(feature_dag,feature_rows,local_flows,LOWER,UPPER,max_nodes=max_nodes)
        if program['status']!='ready':raise ValueError('Support compilation: '+str(program['reason']))
        declaration=dict(source_fingerprint=carrier['declaration']['source_fingerprint'],
            physical_input_bounds=carrier['declaration']['physical_input_bounds'],
            chart_source_tangent_bounds=carrier['declaration']['chart_source_tangent_bounds'],
            original_row_bindings=carrier['declaration']['row_bindings'],
            axis=axis,sample_indices=samples,row_keys=keys,original_flows=flow,local_flows=local_flows,
            sample_count=graph.n_samples,sample_step=graph.dt,
            feature_bindings=tuple(bindings),feature_rows=feature_rows,lower=LOWER,upper=UPPER,
            feature_dag_fingerprint=arithmetic.dag_fingerprint(feature_dag),
            cost_dag_fingerprint=arithmetic.dag_fingerprint(program['dag']),
            all18_parameters_retained=True,physical_prism_order_unchanged=True,
            derivative_theorem='SEVEN_DEGREE_GENERATOR_GAP_2026_09_27 eq1',
            original_optical_source_reconstructed=True,feature_program_has_no_ray_evaluation=True,
            exact_rotor_unit_clamps=True,extra_source_constraints_remain_obligations=True,
            only_seven_degree_source_intersection_covered=True,
            source_complement_unresolved=True,native_angular_membership_proved=False,
            physical_existence_proved=False,optical_exclusion_proved=False,
            no_fourier_tail_premise=True)
        if _fingerprint(graph)!=declaration['source_fingerprint']:raise ValueError('Source changed during feature compilation')
        out.update(status='ready',dag=program['dag'],feature_dag=feature_dag,
            feature_program=program,carrier=carrier,declaration=declaration,
            settings=dict(max_nodes=max_nodes),fingerprint=corners._digest(declaration),
            node_count=len(program['dag'].nodes))
    except (ValueError,TypeError,KeyError,IndexError,AttributeError,ArithmeticError) as error:out['reason']=str(error)
    return out


def verify_seven_degree_flow_source(graph,axis,flows,compiled):
    try:
        actual=compile_seven_degree_flow_source(graph,axis,flows,**compiled['settings'])
        return actual['status']=='ready' and actual==compiled and corners._digest(actual)==corners._digest(compiled)
    except (ValueError,TypeError,KeyError,IndexError,AttributeError,ArithmeticError):return False


def certify_seven_degree_flow_source(graph,axis,flows,compiled,inputs,targets,rms_error,**settings):
    """Numerical optical/rotor API; deliberately unexecuted by source controls."""
    if not verify_seven_degree_flow_source(graph,axis,flows,compiled):raise ValueError('Actual source replay failed')
    declaration=compiled['declaration'];box=residual.source_input_box(compiled['carrier'],inputs)
    keys=declaration['row_keys']
    if not isinstance(targets,dict) or set(targets)!=set(keys) or any(type(k) is not tuple or any(type(v) is not int for v in k) for k in targets):
        raise ValueError('Exact selected sample/axis target mapping required')
    values=tuple(partial._q(targets[key]) for key in keys)
    if 'max_nodes' in settings and settings['max_nodes']!=compiled['settings']['max_nodes']:
        raise ValueError('Node cap differs from compiled source context')
    settings=dict(settings,max_nodes=compiled['settings']['max_nodes'])
    proof=certify_support_flow(compiled['feature_dag'],box,declaration['feature_rows'],
        declaration['local_flows'],LOWER,UPPER,values,rms_error,declaration['sample_count'],**settings)
    if _fingerprint(graph)!=declaration['source_fingerprint']:raise ValueError('Source changed during whole-cell bound')
    return dict(schema=SCHEMA+'.optical_certificate',status=proof['status'],reason=proof['reason'],
        source_fingerprint=declaration['source_fingerprint'],compiled_fingerprint=compiled['fingerprint'],
        physical_inputs=box,row_keys=keys,values=values,proof=proof,
        source_bound_support_verified=proof['status']=='ready',
        selected_axis_incompatibility_proved=proof['flow_certificate'] is not None and proof['flow_certificate']['excluded'],
        physical_existence_proved=False,full18_recovery_proved=False,
        native_angular_membership_proved=False,source_complement_unresolved=True)


def verify_seven_degree_flow_certificate(graph,axis,flows,compiled,inputs,targets,rms_error,certificate):
    try:
        actual=certify_seven_degree_flow_source(graph,axis,flows,compiled,inputs,targets,rms_error,**certificate['proof']['settings'])
        return actual==certificate and corners._digest(actual)==corners._digest(certificate)
    except (ValueError,TypeError,KeyError,IndexError,AttributeError,ArithmeticError):return False
