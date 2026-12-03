"""Uniform finite arithmetic bounds, tested without optical observations."""
from __future__ import annotations

import json
import sys
from fractions import Fraction as F
from itertools import product
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

from risley_lattice.validated_arithmetic import (
    DyadicContext,WidthContext,chebyshev_columns,exact_least_squares,
    projected_step_from_enclosures,uniform_arithmetic_certificate,
    TAYLOR_FROM_CHEB,CUBIC_POWERS,uniform_remainder_arithmetic_certificate,
    preseed_arithmetic_certificate,bisect_normal_quintic,_FormalSeries,
    evaluate_normal_preseed,
)
from risley_lattice.rotor_validated_arithmetic import (
    RationalComplex as RC,exact_complex_solve,exact_prony_coefficients,
    cubic_newton_steps,frequency_from_prony_root,atan_small_interval,
    exact_varpro_frequency_step,rotor_arithmetic_certificate,
    phase_turns_point,phase_degrees_exact,midpoint_phase_turns,
)


def serialize(value):
    if isinstance(value,F):
        return {"exact":str(value),"display":float(value)}
    if isinstance(value,dict): return {k:serialize(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)): return [serialize(v) for v in value]
    return value


def contains(interval,value):
    assert interval.lower<=F(value)<=interval.upper


def main():
    ctx=DyadicContext(128)
    for a,b in ((F(1,3),F(2,7)),(F(-13,17),F(19,23)),(F(5,4),F(-7,3))):
        x,y=ctx.interval(a),ctx.interval(b)
        contains(x+y,a+b);contains(x-y,a-b);contains(x*y,a*b);contains(x/y,a/b)
    for value in (F(2),F(1,3),F(1,10**20),F(12345,7)):
        root=ctx.interval(value).sqrt()
        assert root.lower**2<=value<=root.upper**2
    pi=ctx.pi()
    assert F('3.1415926535897932384626433832795')<pi.lower
    assert pi.upper<F('3.1415926535897932384626433832796')
    budget=WidthContext(128)
    sine_budget,cosine_budget=budget.sincos()
    for turns in (F(0),F(1,4),F(-1,4),F(1,2),F(1,8),F(17,61),F(10999,200)):
        sine,cosine=ctx.sincos_turns(turns)
        contains(sine*sine+cosine*cosine,1)
        assert sine.width<=sine_budget.width and cosine.width<=cosine_budget.width
        if turns==0: contains(sine,0);contains(cosine,1)
        if turns==F(1,4): contains(sine,1);contains(cosine,0)
        if turns==F(-1,4): contains(sine,-1);contains(cosine,0)
        if turns==F(1,2): contains(sine,0);contains(cosine,-1)
        if turns==F(1,8):
            contains(sine*sine,F(1,2));contains(cosine*cosine,F(1,2))

    # A 200-row NONOPTICAL polynomial fixture, with 35 known independent
    # tensor-Chebyshev columns and non-dyadic rational polynomial coefficients.
    grid=list(product((F(-1),F(-1,2),F(0),F(1,2),F(1)),repeat=3))
    grid+=grid[:75]
    design=[chebyshev_columns([ctx.interval(v) for v in row]) for row in grid]
    assert all(entry.width==0 for row in design for entry in row)
    exact_design=[[entry.midpoint for entry in row] for row in design]
    truth=[F((-1)**j,j+37) for j in range(35)]
    values=[sum((a*b for a,b in zip(row,truth)),F(0)) for row in exact_design]
    assert exact_least_squares(exact_design,values)==truth
    C=[[F(int(i==j)) for j in range(40)] for i in range(12)]
    data=[(v,-2*v) for v in values]
    forward=[(ctx.interval(0),ctx.interval(0)) for _ in range(200)]
    epsilon=F(1,16)
    proposal=projected_step_from_enclosures([0]*12,data,forward,[design,design],C,epsilon,bits=128)
    exact_coefficients=[sum((F(a)*b for a,b in zip(row,truth)),F(0))/epsilon**sum(power)
                        for row,power in zip(TAYLOR_FROM_CHEB,CUBIC_POWERS)]
    # The supplied observations are first enclosed dyadically, so even this
    # exact polynomial fixture includes a certified quantization perturbation.
    fixture_error=max(abs(a-b) for a,b in zip(proposal,exact_coefficients[:12]))
    assert fixture_error < F(1,10**30)
    assert all(ctx.scale % value.denominator==0 for value in proposal)
    # Formal Taylor arithmetic is checked on rational reciprocal and sqrt
    # identities, independently of any ray propagation evaluation.
    series=_FormalSeries([ctx.interval(2),ctx.interval(1)]+[ctx.interval(0) for _ in range(3)])
    inverse=series.reciprocal();square=series.sqrt()*series.sqrt()
    for j in range(5):
        contains(inverse.coefficients[j],F((-1)**j,2**(j+1)))
        contains(square.coefficients[j],2 if j==0 else (1 if j==1 else 0))

    # Pure algebraic three-tone fixture, not an optical sample record.
    roots=[RC(-1),RC(F(3,5),F(4,5)),RC(F(3,5),F(-4,5))]
    powers=[RC(1)]*3;samples=[]
    for k in range(7):
        samples.append(RC(7,2)+F(1,16)*sum((a*p for a,p in zip((4,5,-6),powers)),RC(0)))
        powers=[p*z for p,z in zip(powers,roots)]
    prony=exact_prony_coefficients(samples,F(1,16))
    assert prony==[RC(1),RC(F(-1,5)),RC(F(-1,5))]
    for root in roots:
        computed=cubic_newton_steps(prony,root+F(1,10000),bits=384)
        assert (computed-root).norm_squared()<F(1,10**220)
    decoded=frequency_from_prony_root(RC(-1),F(5,12),bits=384)
    contains(decoded,F(5,12))
    atan5,atan239=atan_small_interval(F(1,5)),atan_small_interval(F(1,239))
    pi384=DyadicContext(384).pi()
    identity=16*atan5-4*atan239-pi384
    contains(identity,0)
    zero_phase=atan_small_interval(F(0))
    stored=phase_turns_point(zero_phase)
    assert 2**384 % stored.denominator==0
    assert phase_degrees_exact(stored)==360*stored
    assert midpoint_phase_turns(stored,F(31,10))==stored+F(31,10)*F(199,40)
    # Full VarPro derivative signs and exact GN normal equations on a small
    # rational matrix fixture with a nonzero residual.
    A=[[RC(1)] for _ in range(4)]
    vectors=[[2,-2,0,0],[2,2,-4,0],[2,2,2,-6]]
    derivatives=[[[RC(v)] for v in row] for row in vectors]
    b=[RC(1+F(vectors[0][i],100)+F(vectors[1][i],50)-F(vectors[2][i],100)) for i in range(4)]
    step,gn=exact_varpro_frequency_step(A,derivatives,b)
    for j,vector in enumerate(vectors):
        extra=sum((F(v)*r.real for v,r in zip(vector,gn['residual'])),F(0))/4
        assert gn['jacobian_columns'][j]==[RC(-v-extra) for v in vector]
    for row,gradient in zip(gn['real_gram'],gn['real_gradient']):
        assert sum((a*b for a,b in zip(row,step)),F(0))+gradient==0

    source=ROOT/'experiments/results/quadratic_physical_2026_09_22/physical_jet_tolerance.json'
    box=json.loads(source.read_text(encoding='utf-8'))['startup_boxes'][-1]['certificate']
    cases=[]
    for bits in (64,96,128):
        for epsilon in (F(1,16),F(1,1024),F(1,4096)):
            result=uniform_arithmetic_certificate(box['center'],box['radii'],box['left_inverse_binary'],
                                                  epsilon,bits=bits,speed_radius=F(1,2000))
            result['weighted_update_error_below_1e_7']=result['weighted_update_error_bound']<F(1,10**7)
            cases.append(result)
    assert all(case['weighted_update_error_below_1e_7'] for case in cases if case['bits']==128)
    assert any(not case['weighted_update_error_below_1e_7'] for case in cases if case['bits']==64)
    full_scale_arithmetic=uniform_arithmetic_certificate(box['center'],box['radii'],box['left_inverse_binary'],
                                      F(1,2**24),bits=384,speed_radius=F(1,2000))
    assert full_scale_arithmetic['weighted_update_error_bound']<F(1,10**70)
    remainder_cases=[];rotor_cases=[]
    for bits in (256,384):
        for epsilon in (F(1,2**20),F(1,2**24)):
            remainder=uniform_remainder_arithmetic_certificate(box['center'],box['radii'],epsilon,bits=bits)
            remainder_cases.append(remainder)
            rotor=rotor_arithmetic_certificate(epsilon,bits=bits,
                        record_arithmetic_error=remainder['maximum_remainder_evaluation_width'])
            rotor['frequency_step_below_1e_52']=rotor['frequency_GN_step_error_bound']<F(1,10**52)
            rotor['phase_error_below_1e_50']=rotor['phase_readout_error_bound']<F(1,10**50)
            rotor_cases.append(rotor)
    assert all(c['frequency_step_below_1e_52'] and c['phase_error_below_1e_50'] for c in rotor_cases if c['bits']==384)
    entry_path=ROOT/'experiments/results/constructive_tolerances_2026_09_22/preseed_entry.json'
    entry=json.loads(entry_path.read_text(encoding='utf-8'))['full18_composition_epsilon_2m24_case']['readout']
    input_radii=[F(a)+F(b) for a,b in zip(entry['normal_coefficient_radius'],entry['coefficient_error_upper'])]
    preseed=preseed_arithmetic_certificate(entry['normal_coefficient_midpoint'],input_radii,
                  entry['root_argument_gain_valid_interval'],entry['root_argument_error_gain_upper'],bits=192)
    assert preseed['maximum_combined_hardware_error']<F(1,10**12)
    root,root_error=bisect_normal_quintic(entry['normal_coefficient_midpoint'],steps=64,bits=192)
    assert root_error<=preseed['root_midpoint_error_bound']
    evaluated,execution=evaluate_normal_preseed(entry['normal_coefficient_midpoint'])
    assert all(2**192 % value.denominator==0 for value in evaluated)
    for fn in (lambda:ctx.interval(-1,1).reciprocal(),lambda:ctx.interval(-2,-1).sqrt(),
               lambda:exact_least_squares([[1,1],[2,2]],[1,2]),lambda:DyadicContext(16)):
        try:fn()
        except (ValueError,ZeroDivisionError):pass
        else:raise AssertionError('Invalid arithmetic input accepted')
    payload=dict(scope='Uniform finite arithmetic certificate; algebraic/polynomial controls only',
                 arithmetic='Python exact integers/Fractions and integer square root; no float/libm/BLAS assumptions',
                 optical_record_evaluations=0,
                 primitive_and_trigonometric_controls_passed=True,
                 exact_35_column_rational_polynomial_LS_passed=True,
                 nonoptical_polynomial_step_error=fixture_error,
                 negative_controls_passed=True,source_box=str(source.relative_to(ROOT)),
                 cases=cases,remainder_arithmetic_cases=remainder_cases,rotor_arithmetic_cases=rotor_cases,
                 full_scale_physical_arithmetic=full_scale_arithmetic,
                 preseed_arithmetic=preseed,preseed_entry_source=str(entry_path.relative_to(ROOT)),
                 exact_rational_three_tone_Prony_control_passed=True,
                 exact_full_VarPro_derivative_and_GN_controls_passed=True,
                 limitations=['Actual optical records not evaluated','Finite stopping handled by separate contraction proof',
                              'Input/model/rotor errors separate from arithmetic','Exact rational LS is finite but its runtime is not benchmarked on optical data'])
    output=ROOT/'experiments/results/constructive_tolerances_2026_09_22/arithmetic.json'
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(serialize(payload),indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(output=str(output),polynomial_error=float(fixture_error),
                         preseed_hardware_error=float(preseed['maximum_combined_hardware_error']),
                         rotor_cases=[dict(bits=c['bits'],epsilon=str(c['epsilon']),
                                           GN_step_error=float(c['frequency_GN_step_error_bound']),
                                           phase_error=float(c['phase_readout_error_bound'])) for c in rotor_cases],
                         cases=[dict(bits=c['bits'],epsilon=str(c['epsilon']),
                                     weighted_update_error=float(c['weighted_update_error_bound']),
                                     meets_1e_7=c['weighted_update_error_below_1e_7']) for c in cases]),indent=2))


if __name__=='__main__':main()
