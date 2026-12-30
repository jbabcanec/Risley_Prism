"""Closed-sector common-product supports with only six rotor dependencies.

Generic numerical controls are separate from original-source compilation.
The actual numerical certificate API is deliberately unexecuted in controls.
"""
from fractions import Fraction as F
from itertools import product
from . import center_expression_arithmetic_2026_09_27 as arithmetic
from . import partial_inner_minorant_v13_2026_09_27 as partial
from . import affine_corner_minorant_v14_2026_09_27 as corners
from . import flat_terminal_reference_source_v18_2026_09_27 as flat
from . import shared_flat_baseline_v18_2026_09_27 as baseline
from .output_transmission_margins_2026_09_27 import _fingerprint

SCHEMA='risley.rotor_product_support.v19'
ROTORS=('h1','h2','h3','p1','p2','p3')
DIRECT_LOWER=(F(59,200),F(6,25),F(8337,88000))
UPPER=(F(11,2),F(11,2),F(6))
COEFFICIENTS=tuple('rotor_product:coefficient:'+str(j) for j in range(3))
CORNER_OUTPUTS=tuple('rotor_product:corner:'+str(j) for j in range(16))


def _append_corners(builder,outputs,coefficients,distance,endpoints):
    if any(name in outputs for name in CORNER_OUTPUTS):raise ValueError('Reserved corner output collision')
    bindings=[]
    for index,sides in enumerate(product((0,1),repeat=4)):
        dd=distance[sides[0]];amps=tuple(endpoints[j][sides[j+1]] for j in range(3))
        total=builder.constant(0)
        for amp,coefficient in zip(amps,coefficients):total=total+dd*amp*coefficient
        name=CORNER_OUTPUTS[index];outputs[name]=total
        bindings.append(dict(index=index,sides=sides,output_name=name,output_node=total.index))
    return tuple(bindings)


def product_vertices(distance_interval,amplitude_intervals):
    """Exact vertices of the generic positive common-product relaxation."""
    distance=partial._pair(distance_interval);amplitudes=tuple(partial._pair(v) for v in amplitude_intervals)
    if distance[0]<=0 or len(amplitudes)!=3 or any(v[0]<0 for v in amplitudes):
        raise ValueError('Positive common distance and three nonnegative amplitude intervals required')
    return tuple((distance[b[0]],)+tuple(distance[b[0]]*amplitudes[j][b[j+1]] for j in range(3))
                 for b in product((0,1),repeat=4))


def compile_product_corners(dag,*,coefficient_outputs,distance_interval,amplitude_intervals,max_nodes=650000):
    """Generic coefficients on a shared nonlinear DAG, with external products."""
    out=dict(schema=SCHEMA+'.generic_program',status='unresolved',reason=None,dag=None,
        actual_source_binding_verified=False,actual_optical_exclusion_proved=False)
    try:
        source=arithmetic._normalize_dag(dag);names=tuple(coefficient_outputs)
        if len(names)!=3 or len(set(names))!=3 or any(type(n) is not str or n not in dict(source.outputs) for n in names):
            raise ValueError('Three distinct actual coefficient outputs required')
        if type(max_nodes) is not int or max_nodes<0:raise ValueError('Nonnegative node cap required')
        distance=partial._pair(distance_interval);amps=tuple(partial._pair(v) for v in amplitude_intervals)
        vertices=product_vertices(distance,amps)
        builder=corners._Builder(source,max_nodes);outputs={n:arithmetic.Expr(builder,j) for n,j in source.outputs}
        bindings=_append_corners(builder,outputs,tuple(outputs[n] for n in names),distance,
            tuple(tuple(builder.constant(v) for v in pair) for pair in amps))
        program=builder.freeze(outputs)
        out.update(status='ready',dag=program,coefficient_outputs=names,distance_interval=distance,
            amplitude_intervals=amps,product_vertices=vertices,corner_bindings=bindings,
            source_fingerprint=arithmetic.dag_fingerprint(source),settings=dict(max_nodes=max_nodes),
            all16_corners_retained=True,original_prefix_retained=True)
    except (ValueError,TypeError,KeyError,IndexError,AttributeError,ArithmeticError) as error:out['reason']=str(error)
    return out


def _enclose(program,inputs,rhs,noise_squared,*,bits=128,max_nodes=650000,max_operations=2500000,max_rational_bits=16384):
    rhs=partial._q(rhs);noise=tuple(partial._q(v) for v in noise_squared)
    if len(noise)!=2 or min(noise)<0:raise ValueError('Two exact nonnegative squared noise supports required')
    settings=dict(bits=bits,max_nodes=max_nodes,max_operations=max_operations,max_rational_bits=max_rational_bits)
    out=dict(schema=SCHEMA+'.generic_certificate',status='unresolved',reason=program['reason'],excluded=False,
        rhs=rhs,noise_squared=noise,program=program,evaluation=None,actual_optical_exclusion_proved=False,
        full18_recovery_proved=False,source_binding_verified=False,settings=settings)
    if program['status']!='ready':return out
    # Reconstructed programs always contain every canonical corner. No caller
    # provides a shortened corner list to this numerical implementation.
    if tuple(v['output_name'] for v in program['corner_bindings'])!=CORNER_OUTPUTS:
        raise ValueError('All sixteen canonical corner expressions required')
    box=partial._box(program['dag'],inputs)
    result=arithmetic.evaluate_dag(program['dag'],box,include_trace=False,**settings)
    out.update(inputs=box,evaluation=result,settings=settings)
    if result['status']!='ready':out['reason']=result['reason'];return out
    upper_bounds=tuple(result['output_intervals'][name][1] for name in CORNER_OUTPUTS)
    support=max(upper_bounds);gap=rhs-support
    excluded=baseline._strict_radical_sum(gap,*noise)
    out.update(status='excluded' if excluded else 'unresolved',excluded=excluded,
        reason='strict_product_support_gap' if excluded else 'no_strict_gap',
        corner_upper_bounds=upper_bounds,support_upper=support,gap=gap)
    return out


def certify_product_corners(dag,inputs,*,coefficient_outputs,distance_interval,amplitude_intervals,rhs,noise_squared=(0,0),**settings):
    program=compile_product_corners(dag,coefficient_outputs=coefficient_outputs,distance_interval=distance_interval,
        amplitude_intervals=amplitude_intervals,max_nodes=settings.get('max_nodes',650000))
    return _enclose(program,inputs,rhs,noise_squared,**settings)


def verify_product_corners(dag,inputs,certificate,**context):
    try:
        actual=certify_product_corners(dag,inputs,**context,**certificate['settings'])
        return actual==certificate and corners._digest(actual)==corners._digest(certificate)
    except (ValueError,TypeError,KeyError,IndexError,AttributeError,ArithmeticError):return False


def _sector_box(box,sector):
    signs=tuple(sector)
    if len(signs)!=3 or any(type(v) is not int or v not in (-1,1) for v in signs):raise ValueError('Three closed wedge signs required')
    restricted=dict(box);magnitude=[]
    for j,sign in enumerate(signs,1):
        lo,hi=box['a'+str(j)]
        if sign==1:lo=max(lo,F(0));pair=(lo,hi)
        else:hi=min(hi,F(0));pair=(-hi,-lo)
        if lo>hi:raise ValueError('Empty declared wedge-sector intersection')
        restricted['a'+str(j)]=(lo,hi);magnitude.append(pair)
    return signs,restricted,tuple(magnitude)


def compile_rotor_product_source(graph,dual,sector,*,inputs=None,row_keys=None,max_nodes=650000):
    """Actual-source symbolic compilation with NO target values or evaluations."""
    out=dict(schema=SCHEMA+'.source_program',status='unresolved',reason=None,dag=None,
        optical_expression_evaluations=0,physical_rotor_numerical_evaluations=0,observations_instantiated=0,
        physical_existence_proved=False,actual_optical_exclusion_proved=False)
    try:
        carrier=flat.compile_flat_terminal_reference(graph,row_keys=row_keys,max_nodes=max_nodes)
        if carrier['status']!='ready':raise ValueError('Original source: '+str(carrier['reason']))
        declaration=carrier['declaration'];bounds=declaration['candidate_input_bounds']
        box=flat.candidate_input_box(carrier,bounds if inputs is None else inputs)
        signs,covered,tangent=_sector_box(box,sector);keys=declaration['row_keys']
        weights=tuple(partial._q(v) for v in dual)
        if len(weights)!=len(keys):raise ValueError('One fixed exact dual per original selected row required')
        masses=tuple(sum((w for w,(_,a) in zip(weights,keys) if a==axis),F(0)) for axis in (0,1))
        if masses!=(0,0):raise ValueError('Each axis requires exactly zero dual mass')
        builder=flat._ExactSubstitutionBuilder(carrier['dag'],max_nodes)
        outputs={n:arithmetic.Expr(builder,i) for n,i in carrier['dag'].outputs}
        coefficients=[];wanted=set(keys);maximum=max(k for k,a in keys)
        weight_map=dict(zip(keys,weights))
        for j in range(3):
            h=builder.input('h'+str(j+1));p=builder.input('p'+str(j+1))
            C,S=(1-p.square())/(1+p.square()),2*p/(1+p.square())
            co,si=(1-h.square())/(1+h.square()),2*h/(1+h.square())
            coefficient=builder.constant(0)
            for k in range(maximum+1):
                for axis,u in ((0,C),(1,S)):
                    if (k,axis) in wanted and weight_map[k,axis]:
                        value=signs[j]*weight_map[k,axis]*u
                        coefficient=coefficient+builder.maximum(DIRECT_LOWER[j]*value,UPPER[j]*value)
                if k<maximum:C,S=builder.clip(co*C-si*S,-1,1),builder.clip(si*C+co*S,-1,1)
            if COEFFICIENTS[j] in outputs:raise ValueError('Reserved coefficient output collision')
            coefficients.append(coefficient);outputs[COEFFICIENTS[j]]=coefficient
        amplitude_endpoints=[]
        for pair in tangent:
            values=[]
            for endpoint in pair:
                t=builder.constant(endpoint);values.append(t/(1+t.square()).sqrt())
            amplitude_endpoints.append(tuple(values))
        bindings=_append_corners(builder,outputs,coefficients,covered['d_W'],tuple(amplitude_endpoints))
        program=builder.freeze(outputs)
        dependencies=flat.input_ancestors(program,COEFFICIENTS+CORNER_OUTPUTS)
        if any(set(v)-set(ROTORS) for v in dependencies.values()):raise ValueError('Eliminated nuisance input survived in rotor support')
        if program.input_names!=flat.INPUT_NAMES:raise ValueError('All eighteen original inputs required')
        d=dict(source_fingerprint=declaration['source_fingerprint'],row_keys=keys,sample_count=graph.n_samples,sample_step=graph.dt,
            physical_inputs=box,covered_sector_box=covered,sector=signs,dual=weights,axis_masses=masses,
            magnitude_tangent_intervals=tangent,distance_interval=covered['d_W'],
            amplitude_endpoint_nodes=tuple(tuple(v.index for v in pair) for pair in amplitude_endpoints),
            coefficient_outputs=COEFFICIENTS,corner_dependencies=dependencies,retained_nonlinear_names=ROTORS,
            direct_output_lower=DIRECT_LOWER,upper=UPPER,all18_candidate_inputs_retained=True,
            all16_common_product_vertices=True,original_prefix_retained=True,
            zero_wedges_retained_in_both_closed_sectors=True,all8_sectors_required_for_crossing_box=True,
            original_candidate_constraints_remain_obligations=True,
            direct_fifteen_degree_output_qualification_verified=False,
            source_formula_row_clock_binding_verified=True,full18_recovery_proved=False,
            original_whole_candidate_box_excluded=False,dag_fingerprint=arithmetic.dag_fingerprint(program))
        if _fingerprint(graph)!=d['source_fingerprint']:raise ValueError('Source changed during compilation')
        out.update(status='ready',dag=program,carrier=carrier,corner_bindings=bindings,declaration=d,
            node_count=len(program.nodes),settings=dict(max_nodes=max_nodes),fingerprint=corners._digest(d))
    except (ValueError,TypeError,KeyError,IndexError,AttributeError,ArithmeticError) as error:out['reason']=str(error)
    return out


def verify_rotor_product_source(graph,compiled,dual,sector,*,inputs=None,row_keys=None):
    try:
        actual=compile_rotor_product_source(graph,dual,sector,inputs=inputs,row_keys=row_keys,**compiled['settings'])
        return actual['status']=='ready' and actual==compiled and corners._digest(actual)==corners._digest(compiled)
    except (ValueError,TypeError,KeyError,IndexError,AttributeError,ArithmeticError):return False


def certify_rotor_product_source(graph,compiled,dual,sector,targets,*,inputs=None,row_keys=None,axis_rms,**settings):
    """Future numerical source API, never executed by the source-only controls."""
    if not verify_rotor_product_source(graph,compiled,dual,sector,inputs=inputs,row_keys=row_keys):raise ValueError('Original source replay failed')
    d=compiled['declaration'];keys=d['row_keys'];box=d['covered_sector_box']
    if type(targets) is not dict or set(targets)!=set(keys) or any(type(key) is not tuple or len(key)!=2 or any(type(v) is not int for v in key) for key in targets):
        raise ValueError('Exactly the actual selected target keys required')
    values=tuple(partial._q(targets[key]) for key in keys);eta=tuple(partial._q(v) for v in axis_rms)
    rows=tuple((k,a,()) for k,a in keys)
    guard=baseline.direct_row_qualification(box,values,rows,sample_count=d['sample_count'],axis_rms=eta)
    out=dict(schema=SCHEMA+'.source_certificate',status='unresolved',excluded_sector=False,proof=None,
        declaration_fingerprint=compiled['fingerprint'],row_values=values,axis_rms=eta,qualification=guard,
        original_whole_candidate_box_excluded=False,physical_existence_proved=False,full18_recovery_proved=False,
        actual_optical_exclusion_proved=False)
    if not guard['qualified']:out['reason']='direct_row_qualification_unresolved';return out
    rhs=sum(w*y for w,y in zip(d['dual'],values))
    noise=tuple(d['sample_count']*eta[a]**2*sum((w*w for w,(_,axis) in zip(d['dual'],keys) if axis==a),F(0)) for a in (0,1))
    proof=_enclose(compiled,box,rhs,noise,**settings)
    if _fingerprint(graph)!=d['source_fingerprint']:raise ValueError('Source changed during numerical proof')
    out.update(status='excluded_sector' if proof['excluded'] else 'unresolved',excluded_sector=proof['excluded'],
        proof=proof,reason=proof['reason'],actual_optical_exclusion_proved=proof['excluded'],
        covered_sector_box=box,sector=d['sector'])
    return out


def verify_rotor_product_certificate(graph,compiled,dual,sector,targets,certificate,*,inputs=None,row_keys=None,axis_rms):
    try:
        settings=certificate['proof']['settings'] if certificate.get('proof') is not None else {}
        actual=certify_rotor_product_source(graph,compiled,dual,sector,targets,inputs=inputs,row_keys=row_keys,axis_rms=axis_rms,**settings)
        return actual==certificate and corners._digest(actual)==corners._digest(certificate)
    except (ValueError,TypeError,KeyError,IndexError,AttributeError,ArithmeticError):return False
