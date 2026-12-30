"""Original-source terminal harmonic program; compilation has no observations.

Numerical certification is implemented separately and must not be called by
source-only controls. It retains all18 unknowns on explicit closed15° sectors.
"""
from fractions import Fraction as F

from . import center_expression_arithmetic_2026_09_27 as arithmetic
from . import partial_inner_minorant_v13_2026_09_27 as partial
from . import affine_corner_minorant_v14_2026_09_27 as corners
from . import terminal_harmonic_sharp_v18_2026_09_27 as sharp
from .output_transmission_margins_2026_09_27 import _fingerprint

SCHEMA='risley.terminal_harmonic_source.v18'
AFFINE=('d_W','gap','source_x','source_y')
CORRELATION='source_terminal_harmonic:unpolarized'


def _samples(graph,selected_samples):
    result=tuple(range(graph.n_samples)) if selected_samples is None else tuple(selected_samples)
    if not result or len(set(result))!=len(result) or any(type(k) is not int or not 0<=k<graph.n_samples for k in result):
        raise ValueError('Distinct original sample indices required')
    return result


def compile_harmonic_source(graph,*,selected_samples=None,max_nodes=650000):
    from . import flat_terminal_reference_source_v18_2026_09_27 as flat
    out=dict(schema=SCHEMA+'.compile',status='unresolved',reason=None,dag=None,
        optical_numerical_evaluations=0,physical_rotor_numerical_evaluations=0,
        observations_instantiated=0,physical_existence_proved=False)
    try:
        if type(max_nodes) is not int or max_nodes<0:raise ValueError('Nonnegative node cap required')
        samples=_samples(graph,selected_samples);keys=tuple((k,axis) for k in samples for axis in (0,1))
        reference=flat.compile_flat_terminal_reference(graph,row_keys=keys,max_nodes=max_nodes)
        if reference['status']!='ready':raise ValueError('Flat source: '+str(reference['reason']))
        declaration=reference['declaration'];fingerprint=declaration['source_fingerprint']
        builder=corners._Builder(reference['dag'],max_nodes)
        outputs={name:arithmetic.Expr(builder,j) for name,j in reference['dag'].outputs}
        if CORRELATION in outputs:raise ValueError('Reserved correlation output collision')
        h=builder.input('h3');p=builder.input('p3')
        cstep=(1-h.square())/(1+h.square());sstep=2*h/(1+h.square())
        C=(1-p.square())/(1+p.square());S=2*p/(1+p.square())
        unit={};wanted=set(samples)
        for k in range(max(samples)+1):
            if k in wanted:unit[k]=(C,S)
            if k<max(samples):
                C,S=builder.clip(cstep*C-sstep*S,-1,1),builder.clip(sstep*C+cstep*S,-1,1)
        actual={(item['sample'],item['axis']):item for item in declaration['row_bindings']}
        if set(actual)!=set(keys):raise ValueError('Flat-reference row context differs')
        bindings=[];total=builder.constant(0)
        for k,axis in keys:
            item=actual[(k,axis)];name=f'source_terminal_harmonic:y:{k}:{axis}'
            if name in reference['dag'].input_names:raise ValueError('Reserved formal-data input collision')
            ref=outputs[item['reference_output']];weight=unit[k][axis];y=builder.input(name)
            total=total+weight*(y-ref)
            bindings.append(dict(row_key=(k,axis),reference_output=item['reference_output'],
                target_input=name,unit_rotor_node=weight.index))
        outputs[CORRELATION]=total;program=builder.freeze(outputs)
        physical_bounds=declaration['physical_input_bounds']
        if len(physical_bounds)!=18 or set(reference['dag'].input_names)!=set(physical_bounds):
            raise ValueError('Exactly eighteen original physical inputs required')
        d=dict(schema=SCHEMA,source_fingerprint=fingerprint,flat_reference_fingerprint=reference['fingerprint'],
            physical_input_bounds=physical_bounds,physical_input_names=tuple(physical_bounds),
            row_bindings=tuple(bindings),row_keys=keys,selected_samples=samples,
            original_sample_count=graph.n_samples,sample_step=graph.dt,
            correlation_output=CORRELATION,correlation_is_unpolarized=True,affine_names=AFFINE,
            amplitude_coordinate='abs(a3)/sqrt(1+a3^2); a3 is original tangent coordinate',
            wedge_cap_degrees=15,lower_gain_per_distance=sharp.LOWER_GAIN,
            upper_gain_per_distance=sharp.UPPER_GAIN,original_prefix_retained=True,
            all18_unknowns_retained=True,physical_prism_order_unchanged=True,
            original_source_constraints_remain_obligations=True,
            full_prior_coverage_proved=False,outside_fifteen_degree_intersection_unresolved=True,
            native_angular_membership_proved=False,physical_existence_proved=False,
            formal_observations_only=True,dag_fingerprint=arithmetic.dag_fingerprint(program))
        if _fingerprint(graph)!=fingerprint:raise ValueError('Source changed during compilation')
        out.update(status='ready',dag=program,reference=reference,declaration=d,node_count=len(program.nodes),
            settings=dict(max_nodes=max_nodes),fingerprint=corners._digest(d))
    except (ValueError,TypeError,KeyError,AttributeError,IndexError,ArithmeticError) as error:
        out['reason']=str(error)
    return out


def verify_harmonic_source(graph,compiled,*,selected_samples=None):
    try:
        actual=compile_harmonic_source(graph,selected_samples=selected_samples,**compiled['settings'])
        return actual['status']=='ready' and actual==compiled and corners._digest(actual)==corners._digest(compiled)
    except (ValueError,TypeError,KeyError,AttributeError,IndexError,ArithmeticError):return False


def tangent_within_fifteen(value):
    v=abs(partial._q(value))
    # tan15=2-sqrt3. Both sides of the squared comparison are nonnegative.
    return v<2 and (2-v)**2>=3


def sine_amplitude_covers_tangent(tangent_interval,amplitude_interval,sector):
    lo,hi=partial._pair(tangent_interval);amin,amax=partial._pair(amplitude_interval)
    if type(sector) is not int or sector not in (-1,1):raise ValueError('Closed sign sector required')
    if not 0<=amin<=amax<=1:raise ValueError('Nonnegative sine amplitude enclosure required')
    tlo,thi=(lo,hi) if sector==1 else (-hi,-lo)
    return tlo>=0 and amin*amin*(1+tlo*tlo)<=tlo*tlo and thi*thi<=amax*amax*(1+thi*thi)


def margin_gate(value,rms,sample_count,distance_lower):
    y,eta,d=map(partial._q,(value,rms,distance_lower))
    if eta<0 or type(sample_count) is not int or sample_count<1:raise ValueError('Original RMS context required')
    slack=d/14-F(17501,25984)-abs(y)
    return slack>=0 and slack*slack>=sample_count*eta*eta


def certify_harmonic_source(graph,compiled,inputs,targets,*,amplitude_interval,sector,axis_rms,
        selected_samples=None,**settings):
    """Numerical optical/rotor API, intentionally unexecuted in source controls."""
    if not verify_harmonic_source(graph,compiled,selected_samples=selected_samples):
        raise ValueError('Original source replay failed')
    d=compiled['declaration'];bounds=d['physical_input_bounds']
    if type(inputs) is not dict or set(inputs)!=set(bounds) or any(type(n) is not str for n in inputs):
        raise ValueError('Exactly eighteen caller-owned input intervals required')
    box={name:partial._pair(inputs[name]) for name in bounds}
    if any(not bounds[n][0]<=lo<=hi<=bounds[n][1] for n,(lo,hi) in box.items()):
        raise ValueError('Input box escapes original source cell')
    if any(not tangent_within_fifteen(v) for name in ('a1','a2','a3') for v in box[name]):
        raise ValueError('Outside certified fifteen-degree wedge intersection')
    if not sine_amplitude_covers_tangent(box['a3'],amplitude_interval,sector):
        raise ValueError('Sine-amplitude enclosure or closed tangent-sign sector not proved')
    eta=tuple(partial._q(v) for v in axis_rms)
    if len(eta)!=2 or min(eta)<0:raise ValueError('Two nonnegative per-axis RMS allowances required')
    keys=d['row_keys']
    if type(targets) is not dict or set(targets)!=set(keys) or any(type(key) is not tuple or len(key)!=2 or any(type(i) is not int for i in key) for key in targets):
        raise ValueError('Exactly the actual paired sample/axis data required')
    data={key:partial._q(targets[key]) for key in keys}
    if not all(margin_gate(data[key],eta[key[1]],d['original_sample_count'],box['d_W'][0]) for key in keys):
        raise ValueError('Selected compatible rows not certified inside output-margin band')
    full=dict(box)
    for binding in d['row_bindings']:full[binding['target_input']]=data[binding['row_key']]
    proof=sharp.certify_terminal_harmonic(compiled['dag'],full,correlation_output=CORRELATION,
        affine_names=AFFINE,distance_name='d_W',amplitude_interval=amplitude_interval,sector=sector,
        selected_samples=d['selected_samples'],original_sample_count=d['original_sample_count'],axis_rms=eta,**settings)
    if _fingerprint(graph)!=d['source_fingerprint']:raise ValueError('Source changed during numerical proof')
    return dict(schema=SCHEMA+'.certificate',status=proof['status'],reason=proof['reason'],
        compiled_fingerprint=compiled['fingerprint'],source_fingerprint=d['source_fingerprint'],
        physical_inputs=box,row_data=tuple((key,data[key]) for key in keys),axis_rms=eta,
        amplitude_interval=partial._pair(amplitude_interval),sector=sector,sharp_proof=proof,
        optical_correlation_source_association_verified=True,data_margin_hypotheses_verified=True,
        actual_optical_exclusion_proved=proof['relaxation_excluded'],
        physical_existence_proved=False,native_angular_membership_proved=False,
        source_extra_constraints_remain_obligations=True,full_prior_coverage_proved=False,
        full18_recovery_proved=False)


def verify_harmonic_certificate(graph,compiled,inputs,targets,certificate,*,amplitude_interval,
        sector,axis_rms,selected_samples=None):
    try:
        actual=certify_harmonic_source(graph,compiled,inputs,targets,amplitude_interval=amplitude_interval,
            sector=sector,axis_rms=axis_rms,selected_samples=selected_samples,
            **certificate['sharp_proof']['settings'])
        return actual==certificate and corners._digest(actual)==corners._digest(certificate)
    except (ValueError,TypeError,KeyError,AttributeError,IndexError,ArithmeticError):return False
