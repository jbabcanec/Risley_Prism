"""Actual-record conditional exclusions plus independent exact-window controls.

No generator, candidate, optimizer, or actual-record truth is imported. A
separate constant-output analytic control uses zero wedges and zero beam.
"""
import copy
from fractions import Fraction as F
import hashlib
from itertools import product
import json
import platform
import sys
import time
from pathlib import Path

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import fourier_cell as fc
from risley_lattice.validated_arithmetic import DyadicContext


def encode(x):
    if isinstance(x,F):return dict(numerator=x.numerator,denominator=x.denominator)
    raise TypeError(type(x).__name__)


def decode(x):
    if isinstance(x,dict):
        if set(x)=={'numerator','denominator'}:return F(x['numerator'],x['denominator'])
        return {k:decode(v) for k,v in x.items()}
    if isinstance(x,list):return tuple(decode(v) for v in x)
    return x


def exact_window_control(interval,frequency,bin_index,count=200,bits=96):
    """Sum the original finite Hann weights, not its derived quotient."""
    ctx=DyadicContext(bits);I=ctx.interval
    re=im=I(0)
    for k in range(count):
        _,cw=ctx.sincos_turns(F(k,count));weight=(1-cw)/count
        s,c=ctx.sincos_turns(F(k,20)*(frequency-F(20*bin_index,count)))
        re+=weight*c;im+=weight*s
    r=max(abs(re.lower),abs(re.upper));i=max(abs(im.lower),abs(im.upper))
    upper=I(r*r+i*i).sqrt().upper
    bound=fc.dirichlet_cap(interval,bin_index,count,'hann')
    assert upper<bound, (interval,frequency,float(upper),float(bound))
    return dict(frequency_interval=interval,checked_frequency=frequency,bin_index=bin_index,
                direct_finite_sum_modulus_upper=upper,whole_interval_bound=bound)


def main():
    started=time.perf_counter()
    record_path=fc.ROOT/'experiments/global_recovery_2026_11_01/discovery/record.json'
    record=json.loads(record_path.read_text())
    source_at_start=fc.source_hashes()
    controls=[]
    # Test cubic off-band cancellation and both frequency signs, including a
    # band near the20Hz alias. None of these is a sampled optical control.
    for interval,frequency,bin_index in (
        ((F(11,4),F(13,4)),F(3),2),
        ((F(-13,4),F(-11,4)),F(-3),2),
        ((F(1),F(3,2)),F(6,5),2),
        ((F(18),F(19)),F(37,2),2),
        ((F(5),F(6)),F(11,2),0),
        ((F(-6),F(-5)),F(-11,2),0)):
        controls.append(exact_window_control(interval,frequency,bin_index))
    assert fc.dirichlet_cap((F(0),F(0)),0,200,'hann')==1
    assert fc.dirichlet_cap((F(0),F(0)),1,200,'hann')==F(1,2)
    assert fc.dirichlet_cap((F(0),F(0)),2,200,'hann')==0
    assert fc.distance_to_alias_interval(F(-1),F(1))==0
    assert fc.distance_to_alias_interval(F(19),F(21))==0
    assert fc.distance_to_alias_interval(F(1),F(19))==1

    certificates=[]
    for signs in product((-1,1),repeat=3):
        cell=tuple((F(1,2),F(7,2)) if s>0 else (F(-7,2),F(-1,2)) for s in signs)
        c=fc.certify(record,cell,wedge_sine_cap=F(1,20),mean_iterations=8)
        assert c['status']=='excluded' and fc.verify(record,c)
        certificates.append(c)
    assert len({c['strict_gap'] for c in certificates})==1
    assert len({c['optical_envelope']['beam_sine_interval'] for c in certificates})==1
    reference=certificates[-1]

    # Show the new mean contraction's contribution explicitly. This control
    # has the same wide speed cell, full initial beam range, and wedge cap.
    no_mean=fc.certify(record,reference['speed_cell'],wedge_sine_cap=F(1,20),mean_iterations=0)
    assert no_mean['status']=='unresolved'
    rectangular=fc.certify(record,reference['speed_cell'],wedge_sine_cap=F(1,20),
                           window='rectangular',mean_iterations=8)

    # Analytic physical control: zero wedges, zero beams, source(3,-2) make
    # a constant record for every native speed/glass/geometry. This source is
    # generated here independently and supplies no information to the target.
    flat=dict(model='independent_axis',clock='ideal_k_over_20',eta=0,
              positions=[[3,-2]]*200)
    flat_result=fc.certify(flat,reference['speed_cell'],wedge_sine_cap=F(1,20),mean_iterations=8)
    assert flat_result['status']=='unresolved'
    noisy=copy.deepcopy(record);noisy['eta']=1000
    assert fc.certify(noisy,reference['speed_cell'],wedge_sine_cap=F(1,20),mean_iterations=8)['status']=='unresolved'

    tamper_checks=[]
    for name,change in (
        ('wrong_status',lambda c:c.update(status='unresolved')),
        ('changed_speed_cell',lambda c:c.update(speed_cell=((F(0),F(7,2)),)*3)),
        ('zero_remainder',lambda c:c['optical_envelope'].update(remainder_upper=F(0))),
        ('initial_beam_narrowed',lambda c:c.update(initial_beam_sine_interval=(F(-1,10),F(1,10)))),
        ('wrong_window',lambda c:c.update(window='rectangular')),
        ('forged_source_hash',lambda c:c['source_hashes'].update({'fake':'0'}))):
        damaged=copy.deepcopy(reference);change(damaged)
        assert not fc.verify(record,damaged),name
        tamper_checks.append(name)
    # In particular, mutating a returned envelope cannot mutate a cached one.
    assert fc.verify(record,reference)
    shifted=copy.deepcopy(record);shifted['positions'][7][0]+=1
    assert not fc.verify(shifted,reference)
    assert not fc.verify(noisy,reference)
    invalid=0
    for kwargs in (
        dict(bin_index=0),dict(bin_index=1),dict(axis=True),dict(window='unknown'),
        dict(mean_iterations=-1),dict(mean_iterations=True),dict(wedge_sine_cap=True),
        dict(beam_sine_interval=(F(1,2),F(-1,2)))):
        args=dict(wedge_sine_cap=F(1,20));args.update(kwargs)
        try:fc.certify(record,reference['speed_cell'],**args)
        except (ValueError,TypeError):invalid+=1
        else:raise AssertionError('Invalid input accepted: '+str(kwargs))
    full_wedge_reason=None
    try:fc.certify(record,reference['speed_cell'],wedge_sine_cap=F(1,3),mean_iterations=8)
    except ValueError as e:
        assert 'Unresolved physical margin' in str(e)
        full_wedge_reason=str(e)
    assert full_wedge_reason is not None
    assert fc.source_hashes()==source_at_start

    out=dict(schema='actual_record_spectral_cell_checks.v1',status='pass',
        runtime_seconds=time.perf_counter()-started,python=sys.version,platform=platform.platform(),
        runtime_seconds_scope='Through primary controls, before serialization and second JSON-decoded replay',
        record_path=str(record_path.relative_to(fc.ROOT)),
        record_file_sha256=hashlib.sha256(record_path.read_bytes()).hexdigest(),
        sources_at_execution=source_at_start,
        check_script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        all_200_samples_used=True,candidate_or_generator_read=False,
        exclusions=certificates,window_controls=controls,tampering_rejected=tamper_checks,
        changed_record_rejected=True,changed_eta_rejected=True,invalid_inputs_rejected=invalid,
        analytic_flat_physical_control_status=flat_result['status'],
        full_native_beam_range_without_mean_status=no_mean['status'],
        rectangular_with_mean_status=rectangular['status'],
        rectangular_with_mean_gap=rectangular['strict_gap'],
        full_native_wedge_outer_cell_status='unresolved',full_wedge_reason=full_wedge_reason,
        speed_prior_fraction_of_excluded_sign_union=F(6,7)**3,
        contained_native_wedge_degree_interval=(-F(14,5),F(14,5)),
        native_wedge_inclusion_proof='sin(abs(ax)*pi/180)<=abs(ax)*(22/7)/180<=11/225<1/20',
        contained_full_native_prior_volume_fraction=F(8,3375),
        condition='max_i |sin(ax_i)| <=1/20; all other native coordinates initially unrestricted',
        retained_complement='all larger-wedge systems and any speed magnitude below1/2 remain unresolved',
        global_recovery_proved=False,full_original_prior_excluded=False)
    path=HERE/'checks.json'
    path.write_text(json.dumps(out,indent=2,default=encode)+'\n',encoding='utf-8')
    # Exact JSON round trip uses tagged rationals; proof hashes are independent
    # of display rounding. Tuple/list restoration matches this proof schema.
    loaded=decode(json.loads(path.read_text()))
    assert fc.digest(loaded)==fc.digest(out)
    assert all(fc.verify(record,c) for c in loaded['exclusions'])
    print(json.dumps(dict(status='pass',output=str(path),runtime_seconds=out['runtime_seconds'],
        exclusions=len(certificates),strict_gap=float(reference['strict_gap']),
        observed_modulus_lower=float(reference['observed_projection']['modulus_lower']),
        compatible_modulus_upper=float(reference['compatible_projection_upper']),
        derived_beam_sine_interval=list(map(float,reference['optical_envelope']['beam_sine_interval'])),
        speed_prior_fraction=float(F(6,7)**3),invalid_inputs=invalid,
        full_prior_status='unresolved'),indent=2))


if __name__=='__main__':main()
