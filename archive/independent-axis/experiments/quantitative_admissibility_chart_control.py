"""Symbolic common-margin identities and uniform chart-width constants.

No directions are propagated at sample times. No coordinates, observation
arrays, inverse trials, or physical case search are evaluated.
"""
import os
for key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[key] = '1'
from fractions import Fraction as F
import hashlib
import json
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from risley_lattice.constructive_error_budget import serializable
from risley_lattice.validated_arithmetic import DyadicContext


def symbolic_controls():
    import sympy as sp
    q,T,R,c,s = sp.symbols('q T R c s')
    a,b,V = q*c-T*s,q*c-R*s,q*s+R*c
    delta = T-R
    w = (R+V)/(1+c)
    circle = c*c+s*s-1
    def on_face_circle(expression):
        numerator = sp.cancel(expression).as_numer_denom()[0]
        return sp.rem(numerator,circle,s).expand() == 0
    assert sp.expand(b-a-s*delta) == 0
    assert on_face_circle(q-b-s*w)
    assert on_face_circle((w+delta)*b-w*a-delta*q)
    assert sp.expand(b*b+V*V-(q*q+R*R)*(c*c+s*s)) == 0
    # This numerator proves rho=w/(w+Delta)>=d/n when w>=d and
    # 0<Delta<=n-d. x=w-d and y=n-d-Delta are nonnegative.
    n,d,x,y = sp.symbols('n d x y')
    numerator = sp.expand(n*(d+x)-d*((d+x)+(n-d-y)))
    assert sp.expand(numerator-((n-d)*x+d*y)) == 0
    Q,aa,qq,rho = sp.symbols('Q a q rho')
    bb = rho*aa+(1-rho)*qq
    assert sp.expand(Q-bb-(rho*(Q-aa)+(1-rho)*(Q-qq))) == 0
    assert sp.expand(Q+bb-(rho*(Q+aa)+(1-rho)*(Q+qq))) == 0
    # q_s=T/c; these are algebra identities, not sampled prism states.
    aa,BB,cc,ss = sp.symbols('a B c s')
    assert sp.cancel(BB-aa*ss/cc-(BB*cc-aa*ss)/cc) == 0
    v0,v1,v2,v3,d1,d2,d3 = sp.symbols('v0 v1 v2 v3 d1 d2 d3')
    assert sp.cancel((v0/(v1*d1))*(v1/(v2*d2))*(v2/(v3*d3))
                     -v0/(v3*d1*d2*d3)) == 0
    ar,nr,rr = sp.symbols('a n r')
    assert sp.expand(nr*nr*(1-ar*ar)-(nr*nr-ar*ar)+(nr*nr-1)*ar*ar) == 0
    angular_bound = (nr*nr-1+rr*rr)/(nr*nr*rr*rr)
    assert sp.cancel(sp.diff(angular_bound,nr)-2*(1-rr*rr)/(nr**3*rr*rr)) == 0
    assert sp.cancel(sp.diff(angular_bound,rr)+2*(nr*nr-1)/(nr*nr*rr**3)) == 0
    return dict(exact_outgoing_sine_convex_combination=True,
        incoming_weight_lower_bound_numerator_identity=True,
        two_sided_air_slack_propagation=True,
        exact_face_sine_derivative_identity=True,
        source_gain_telescope_and_angular_upper_bound_identities=True,
        retained_time_or_optical_state_evaluations=0)


def uniform_width_controls():
    ctx = DyadicContext(160)
    I = ctx.interval
    nlo,nhi = F(13,10),F(1.8)
    delta = F(1,100)
    Q = I(1-delta).sqrt()
    sin25 = ctx.sincos_turns(F(25,360))[0]
    sin15 = ctx.sincos_turns(F(15,360))[0]
    assert nlo*nlo-1 > F(4,5)**2
    assert 1-F(1,3)**2 > F(9,10)**2
    assert F(4,5)*F(9,10)-F(1,3) == F(29,75) > 0
    assert nhi < 2 and F(2)/F(9,10) == F(20,9)
    assert sin25.upper < F(1,2) and Q.lower > F(9,10)
    assert sin25.lower > F(1,5)
    assert sin15.upper < F(1,3)
    incoming_weight_lower = F(1,20)
    assert F(1,10)/nhi > incoming_weight_lower
    initial_air_slack = F(2,5)
    assert Q.lower-sin25.upper > initial_air_slack
    slack = tuple(initial_air_slack*incoming_weight_lower**j for j in range(4))
    halfwidth = tuple(F(9,20)*slack[j] for j in range(3))
    assert halfwidth == (F(9,50),F(9,1000),F(9,20000))
    assert sin15.lower > max(halfwidth)
    # Each threshold converts air-sine slack to an amplitude interval for
    # every |u|<=1, since |q(a,A*u)-a|<=(20/9)*|A|.
    assert all(F(20,9)*h == gap for h,gap in zip(halfwidth,slack))
    source_lower = 69*I(69).sqrt()/2197000
    source_inverse = 1/source_lower
    assert source_lower.lower > 0 and source_inverse.upper < F('3833.156')
    return dict(common_face_and_forward_square_margin=delta,
        native_glass_interval=(nlo,nhi),native_beam_degrees=(-25,25),
        native_wedge_degrees=(-15,15),
        sine15_interval=(sin15.lower,sin15.upper),
        sine25_interval=(sin25.lower,sin25.upper),Q_interval=(Q.lower,Q.upper),
        generic_face_sine_cap=F(1,3),universal_internal_normal_lower=F(29,75),
        face_q_derivative_upper=F(20,9),
        incoming_convex_weight_lower=incoming_weight_lower,
        initial_air_slack_lower=initial_air_slack,
        air_slack_lower_after_j_prisms=slack,
        conditional_amplitude_interval_halfwidth_lower=halfwidth,
        common_halfwidth_lower=F(9,20000),
        crude_three_prism_native_source_gain_lower=source_lower.lower,
        crude_fixed_other_coordinates_source_noise_gain_upper=source_inverse.upper,
        all_indices_continuous_and_independent=True,
        actual_rotors_and_fixed_hardware_are_chart_inputs=True)


def stronger_source_bound():
    source = ROOT/'experiments/results/constructive_turbo_2026_09_23/prism_margin_domain.json'
    primitive = json.loads(source.read_text())
    assert primitive['status'] == 'PASS'
    bound = primitive['common_one_percent_margin_source_bound']
    exact = lambda value: F(value['exact'])
    initial = primitive['first_prism_quarter_margin']
    assert tuple(map(exact,initial['universal_safe_face_interval'])) == (-F(13,50),F(13,50))
    assert tuple(map(exact,initial['air_interval'])) == (-F(17,40),F(17,40))
    assert exact(initial['exit_margin_squared']) == F(1,4)
    assert exact(bound['common_exit_margin_squared']) == F(1,100)
    factor = exact(bound['feasible_source_interval_midpoint_error_factor'])
    assert factor == F(177,100)*F(167,20)**2/F(9,10) == F(1645451,12000) < 138
    assert exact(bound['source_gain_lower']) == 1/factor
    assert exact(bound['source_ambiguity_width_factor']) == 2*factor
    return dict(first_prism_quarter_margin_report=str(source.relative_to(ROOT)),
        report_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        source_gain_lower=1/factor,
        source_error_factor_at_fixed_other_coordinates=factor,
        two_compatible_sources_width_factor=2*factor,
        no_full_hardware_noise_claim=True)


def nonmonotone_margin_identity():
    # An exact one-interface algebra example: a=1/5,n=3/2,s=-2/15
    # gives q=0, T=n, b=2/15. Flattening makes q=a. This shows a face
    # margin need not improve while flattening; it does not show TIR.
    import sympy as sp
    a,n,s = sp.Rational(1,5),sp.Rational(3,2),-sp.Rational(2,15)
    B,c = sp.sqrt(n*n-a*a),sp.sqrt(1-s*s)
    q,T = a*c+B*s,B*c-a*s
    assert sp.simplify(q) == 0 and sp.simplify(T-n) == 0
    assert sp.simplify(q*c-sp.sqrt(1-q*q)*s-sp.Rational(2,15)) == 0
    assert F(1)-F(1,5)**2 == F(24,25) < 1
    return dict(strict_face_margin_before=F(1),face_margin_at_flat=F(24,25),
        positive_common_margin_preserved=True,
        not_a_counterexample_to_simultaneous_radial_transmission=True,
        algebraic_one_interface_identity_only=True)


def main():
    report = dict(status='PASS',symbolic=symbolic_controls(),
        uniform_native_widths=uniform_width_controls(),
        stronger_source_telescope_bound=stronger_source_bound(),
        flattening_need_not_improve_each_face_margin=nonmonotone_margin_identity(),
        new_result='Quantitative margin preservation and nondegenerate triangular admissibility chart.',
        strict_reverse_order_topology_previously_known=True,
        simultaneous_radial_transmission_theorem_supplied=False,
        observed_data_inverse_or_contraction_theorem_supplied=False,
        optical_record_evaluations=0,physical_state_sequences_evaluated=0)
    paths=(Path(__file__),ROOT/'risley_lattice/validated_arithmetic.py',
           ROOT/'risley_lattice/constructive_error_budget.py')
    report['source_sha256']={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    output=ROOT/'experiments/results/constructive_turbo_2026_09_23/quantitative_admissibility_chart.json'
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(serializable(report),indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(status='PASS',common_margin='.01',
        conditional_halfwidths=[str(x) for x in report['uniform_native_widths']['conditional_amplitude_interval_halfwidth_lower']],
        optical_records=0,radial_or_inverse_claim=False)))


if __name__=='__main__':
    main()
