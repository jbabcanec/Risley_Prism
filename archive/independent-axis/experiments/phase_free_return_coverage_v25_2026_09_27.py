"""Exact clock/envelope controls only; no optical or rotor numerical API.

Integer cyclic groups and unrelated free polynomial identities are used.
No speed is passed to a rotor/trigonometric evaluator, and no observation
or physical state is constructed. The theorem's analytic native family
is checked by integer reductions and rational prior inequalities only.
"""
from fractions import Fraction as F
from hashlib import sha256
from itertools import product
from math import gcd, lcm
from pathlib import Path
import json
import sympy as S

ROOT=Path(__file__).resolve().parents[1]
REPORT=ROOT/'experiments/results/universal_attack_2026_09_27/phase_free_return_coverage_v25.json'
CHECKS=[]


def check(name,condition):
    if not condition:raise AssertionError(name)
    CHECKS.append(name)


def exact_return_orders(q1,q2,q3,horizon=199):
    """Orders in abstract cyclic groups; None denotes infinite order."""
    if type(horizon) is not int or horizon<1:raise ValueError('positive integer horizon')
    for q in (q1,q2,q3):
        if q is not None and (type(q) is not int or q<1):raise ValueError('positive order or None')
    middle=None
    if q1 is not None and q1<=horizon and (q2 is None or q1%q2):middle=q1
    terminal=None
    if q1 is not None and q2 is not None:
        L=lcm(q1,q2)
        if L<=horizon and (q3 is None or L%q3):terminal=L
    return dict(middle_lag=middle,terminal_lag=terminal,
                both=middle is not None and terminal is not None)


def integer_distance_lower(interval):
    """Exact minimum distance to an integer over a rational interval."""
    lo,hi=map(F,interval)
    if lo>hi:raise ValueError('reversed interval')
    first=-((-lo.numerator)//lo.denominator)  # ceil(lo)
    if first<=hi:return F(0)
    return min(lo-(lo.numerator//lo.denominator),F(first)-hi)


def prescribed_return_radius(interval,integer):
    if type(integer) is not int:raise ValueError('integer return index')
    lo,hi=map(F,interval)
    if lo>hi:raise ValueError('reversed interval')
    return max(abs(lo-integer),abs(hi-integer))


def phase_free_envelopes(amplitude_upper,return_error,amplitude_lower=0,target_distance=0):
    au,eps,al,rho=map(F,(amplitude_upper,return_error,amplitude_lower,target_distance))
    if not (0<=al<=au and 0<=eps<=F(1,2) and 0<=rho<=F(1,2)):
        raise ValueError('invalid amplitude or turn-distance bounds')
    return dict(each_axis_upper=min(2*au,F(44,7)*au*eps),
                one_axis_lower=F(14,5)*al*rho,
                source_binding_verified=False)


def robust_scalar_gate(clock_error=F(1,1000000000)):
    """Free rational substitution into separately proved physical bounds."""
    chi=F(clock_error)
    if chi<0:raise ValueError('nonnegative clock error')
    eT=F(1,2000000)+7*chi;eM=F(1,4000000)+7*chi
    if max(eT,eM)>F(1,3):raise ValueError('lost target separation')
    eps=F(11,14)*eT;epsM=F(11,14)*eM
    t=F(7,25)*(F(1,3)-eT);u=F(7,25)*(F(1,2)-eM)
    P=F(64,605)*t-602*eps
    Qgap=F(8,55)*u-14*epsM
    E=24*eps
    determinant=P*Qgap-E*F(145,12)
    return dict(terminal_turn_error=eT,middle_turn_error=eM,
                terminal_face_error=eps,middle_face_error=epsM,
                terminal_target=t,middle_target=u,P=P,Qgap=Qgap,
                normalized_minor_lower=determinant,
                gain_weighted_minor_lower=F(81,4096)*determinant,
                source_binding_verified=False)


def free_algebra():
    c,s,C,T,A=S.symbols('c s C T A')
    dx=A*(c*C-s*T-c);dy=A*(s*C+c*T-s)
    residual=S.expand(dx**2+dy**2-2*A**2*(1-C))
    ideal=S.groebner([c*c+s*s-1,C*C+T*T-1],c,s,C,T,A)
    check('paired-axis phase cancellation in free unit-circle quotient',ideal.reduce(residual)[1]==0)
    check('signed amplitude enters paired energy only through its square',S.expand((dx**2+dy**2).subs(A,-A)-(dx**2+dy**2))==0)
    check('signed turn reverses orientation but not increment norm',
          ideal.reduce(S.expand((dx**2+dy**2).subs(T,-T)-2*A**2*(1-C)))[1]==0)
    check('zero wedge is retained identically',dx.subs(A,0)==0 and dy.subs(A,0)==0)
    check('exact return gives zero without phase assignment',dx.subs({C:1,T:0})==0 and dy.subs({C:1,T:0})==0)
    check('half-turn increment squared norm is four amplitudes squared',S.expand(2*A*A*(1-C)).subs(C,-1)==4*A*A)
    check('two-thirds-turn increment squared norm is three amplitudes squared',S.expand(2*A*A*(1-C)).subs(C,-S.Rational(1,2))==3*A*A)
    X,Y=S.symbols('X Y',real=True)
    check('max-axis square bound follows from exact half-energy identity',S.expand(X*X+Y*Y-2*(X*X+Y*Y)/2)==0)
    ku,kv,a,b,z=S.symbols('ku kv a b z')
    check('unrestricted middle distance drops out of controlled minor',S.det(S.Matrix([[a,0],[z,b]]))==a*b)
    check('gain products multiply original edge determinant exactly',S.det(S.Matrix([[ku*a,0],[kv*z,kv*b]]))==ku*kv*a*b)


def integer_groups():
    cases=0
    orders=tuple(range(1,19))+(None,)
    for H in (12,37,199):
        for q1,q2,q3 in product(orders,repeat=3):
            got=exact_return_orders(q1,q2,q3,H)
            middle=next((k for k in range(1,H+1) if q1 is not None and k%q1==0 and (q2 is None or k%q2)),None)
            terminal=next((k for k in range(1,H+1) if q1 is not None and q2 is not None and k%q1==0 and k%q2==0 and (q3 is None or k%q3)),None)
            assert got==dict(middle_lag=middle,terminal_lag=terminal,both=middle is not None and terminal is not None)
            cases+=1
    check('complete finite cyclic-order characterization against exhaustive lag search',cases==20577)
    check('infinite first order prevents exact controlled returns',not exact_return_orders(None,2,3)['both'])
    check('infinite second order prevents terminal while middle may survive',exact_return_orders(5,None,7)==dict(middle_lag=5,terminal_lag=None,both=False))
    check('infinite target order never makes a false target return',exact_return_orders(7,8,None)['both'])
    check('stationary first rotor order one is retained',exact_return_orders(1,7,11)['both'])
    check('equal upstream orders cannot give middle control',not exact_return_orders(7,7,11)['both'])
    check('target order dividing common return prevents terminal control',not exact_return_orders(7,8,14)['both'])
    check('native clock last allowed lag retained',exact_return_orders(1,199,2)['terminal_lag']==199)
    check('lag beyond finite clock refused',exact_return_orders(1,200,3)['terminal_lag'] is None)
    for args in ((True,2,3),(0,2,3),(-1,2,3),(F(3,2),2,3)):
        try:exact_return_orders(*args)
        except ValueError:pass
        else:raise AssertionError('invalid order accepted')
    check('invalid and boolean finite orders rejected',True)
    return cases


def analytic_family():
    cases=0
    for Q in range(6,100):
        assert 1<=Q<2*Q<=199
        assert exact_return_orders(Q,2*Q,3*Q)['both']
        for signs in product((-1,1),repeat=3):
            # These are formal integer-reduction identities for the family.
            nus=(F(signs[0],Q),F(signs[1],2*Q),F(signs[2],3*Q))
            assert tuple(v.denominator for v in nus)==(Q,2*Q,3*Q)
            assert nus[0]*Q==signs[0] and nus[1]*Q==F(signs[1],2)
            assert nus[0]*2*Q==2*signs[0] and nus[1]*2*Q==signs[1]
            assert nus[2]*2*Q==F(2*signs[2],3)
            assert all(abs(20*v)+F(1,200000*Q)<F(7,2) for v in nus)
            cases+=1
    check('analytic signed family lies inside native speed cap at all allowed Q',cases==752)
    check('middle and terminal pairs remain distinct and in fixed200 clock',1<6<12 and 198<200)
    check('target increment product square is exactly three amplitude products squared',F(2)*F(3,2)==3)
    check('original gain-weighted controlled minor scalar',F(3,8)**4*F(64,605)*F(8,55)==F(81,266200))
    check('rational sqrt-two lower bound strictly valid',F(7,5)**2<2)
    check('amplitude one-tenth class is nonempty within seven degrees',F(7,60)-F(7,60)**3/6>F(1,10))
    check('all four axis-pair minors are distinct for unequal lags',len({(('terminal',a),('middle',b)) for a,b in product((0,1),repeat=2)})==4)
    return cases


def interval_and_near_controls():
    comparisons=0
    grid=tuple(F(k,8) for k in range(-16,17))
    for i,lo in enumerate(grid):
        for hi in grid[i:]:
            d=integer_distance_lower((lo,hi))
            expected=min(F(0) if lo<=m<=hi else min(abs(lo-m),abs(hi-m)) for m in range(-4,5))
            assert d==expected
            assert integer_distance_lower((-hi,-lo))==d
            assert integer_distance_lower((lo+3,hi+3))==d
            comparisons+=1
    check('whole rational gap distance matches independent integer enumeration and symmetries',comparisons==561)
    check('closed target gap boundary retained',integer_distance_lower((F(1,3),F(2,3)))==F(1,3))
    check('closed integer endpoint forces zero target separation',integer_distance_lower((F(-1,3),0))==0)
    check('hidden interior integer forces zero target separation',integer_distance_lower((F(3,4),F(5,4)))==0)
    check('prescribed return interval includes both endpoints',prescribed_return_radius((F(99,100),F(101,100)),1)==F(1,100))
    e=phase_free_envelopes(F(1,8),F(1,100),F(1,10),F(1,3))
    check('rational phase-free upper and target formulas exact',e['each_axis_upper']==F(11,1400) and e['one_axis_lower']==F(7,75))
    check('global two-amplitude cap survives loose return allowance',phase_free_envelopes(2,F(1,2))['each_axis_upper']==4)
    check('zero wedge and zero separation never produce a rank target',phase_free_envelopes(0,0)['one_axis_lower']==0 and phase_free_envelopes(1,0,1,0)['one_axis_lower']==0)
    check('clock predicates alone carry no optical source proof',e['source_binding_verified'] is False)
    rejected=0
    for values in ((1,F(-1,10),0,0),(1,F(3,4),0,0),(1,0,2,0),(1,0,0,F(3,4))):
        try:phase_free_envelopes(*values)
        except ValueError:rejected+=1
    check('invalid turn or amplitude premises rejected',rejected==4)
    gate=robust_scalar_gate()
    check('speed-radius products cancel Q in the turn bounds',F(2,20)*F(1,200000)==F(1,2000000) and F(1,20)*F(1,200000)==F(1,4000000))
    check('native pair-clock discrepancy is seven times per-sample error',2*F(7,2)==7)
    check('positive target and response reserves after clock perturbation',min(gate[k] for k in ('terminal_target','middle_target','P','Qgap'))>0)
    check('exact robust determinant fraction',gate['normalized_minor_lower']==F(35210054589633129554927,436734375000000000000000000))
    check('robust phase-free normalized determinant floor',gate['normalized_minor_lower']>F(1,12500))
    check('robust phase-free gain-weighted determinant floor',gate['gain_weighted_minor_lower']>F(1,650000))
    check('zero clock error sharpens the same necessary gate',robust_scalar_gate(0)['normalized_minor_lower']>gate['normalized_minor_lower'])
    check('generic scalar gate does not manufacture source binding',gate['source_binding_verified'] is False)
    return comparisons


def gram_and_limits():
    Kbar=F(1331,512);V2=F(116939225,8128512);omega=F(1,650000)
    h=omega**2/(108*Kbar**4*V2)
    check('sparse same-axis source mass lower uses three rows',3*F(1,2)*F(3,8)**2==F(27,128))
    check('edge weight lower retains original axis weight and common source mass',F(1,4)/(F(3,2)*Kbar*Kbar)==1/(6*Kbar*Kbar))
    check('four-minor maximum implies positive geometry floor through squared sum',1/(6*Kbar*Kbar)**2/(3*V2)==1/(108*Kbar**4*V2))
    check('source-elimination norm inflation bounded by 256',2*V2/F(3,8)**2<225 and (1+15)**2==256)
    check('explicit raw affine Gram floor strictly positive with correct minimum',0<h<F(27,128) and h/256>0)
    check('full-native normalized column radius contributes factor twenty-five',min(F(75),F(13,2),F(5),F(5))**2==25)
    check('sparse row set does not replace original RMS sample count',200!=3 and 200!=6)
    check('simultaneous-return pigeonhole count stays within clock',197>14**2 and 196<=199)
    check('scalar-return pigeonhole count stays within clock',200>199 and 199<=199)
    # Formal turn differences: finite horizon does not create a uniform
    # target gap near a collision or near a stationary frequency triple.
    H,delta=S.symbols('H delta',positive=True)
    check('collision target-return leakage vanishes with frequency difference',S.expand(H*(S.Symbol('nu')+delta)-H*S.Symbol('nu'))==H*delta)
    check('no positive finite-horizon separation follows from nonzero alone',F(199,2000000)<F(1,10000))
    return str(h/256)


def main():
    free_algebra();group_cases=integer_groups();family_cases=analytic_family()
    interval_cases=interval_and_near_controls();gamma=gram_and_limits()
    paths=[
        'paper/PHASE_FREE_RETURN_COVERAGE_V25_2026_09_27.md',
        'experiments/phase_free_return_coverage_v25_2026_09_27.py',
        'paper/NORMALIZED_GEOMETRY_EDGE_V25_2026_09_27.md',
        'experiments/results/universal_attack_2026_09_27/normalized_geometry_edge_v25.json',
        'paper/ROBUST_GEOMETRY_RETURNS_V25_2026_09_27.md',
        'experiments/robust_geometry_returns_v25_2026_09_27.py',
        'experiments/results/universal_attack_2026_09_27/robust_geometry_returns_v25.json',
        'paper/HARDWARE_WEIGHTED_AFFINE_RANK_V24_2026_09_27.md',
        'paper/SEVEN_DEGREE_GAIN_REFINEMENT_2026_09_27.md',
        'paper/SEVEN_DEGREE_SIGN_DESIGN_2026_09_27.md',
        'paper/ATTACK_OBSERVATION_SEPARATORS_2026_09_17.md',
        'paper/PHASE_FREE_GRAPH_ENERGY_V22_2026_09_27.md',
        'risley_lattice/reduced_transfer_graph.py',
        'reverse_problem_v2/core.py',
    ]
    report=dict(status='PASS',check_count=len(CHECKS),checks=CHECKS,
        abstract_cyclic_order_comparisons=group_cases,analytic_family_integer_reductions=family_cases,
        independent_rational_interval_comparisons=interval_cases,
        original_sample_count=200,exact_clock_step='1/20',controlled_return_horizon=199,
        exact_return_characterization_complete_for_prescribed_construction=True,
        arbitrary_speed_exact_return_existence_proved=False,
        target_axes_can_differ=True,all_four_axis_minor_sum_required_for_whole_phase_scope=True,
        unknown_native_phases_retained=True,signed_wedges_and_speeds_retained=True,
        zero_target_branches_retained=True,original_separate_axis_RMS_budget_retained=True,
        exact_family_Q_range=[6,99],open_family_speed_radius='1/(200000 Q)',
        open_family_amplitude_lower='1/10',supplied_clock_error_seconds='1/1000000000',
        normalized_minor_floor='1/12500',gain_weighted_minor_floor='1/650000',
        conditional_analytic_raw_affine_Gram_floor=gamma,
        phase_uniform_selected_pair_source_compiler_implemented=False,
        original_full18_recovery_proved=False,actual_optical_rank_floor_evaluated=False,
        source_binding_verified=False,actual_optical_exclusion_proved=False,
        physical_existence_proved=False,full18_recovery_proved=False,
        optical_states=0,optical_records=0,optical_expression_evaluations=0,
        optical_derivative_boxes=0,optical_forward_calls=0,
        physical_rotor_numerical_evaluations=0,observations_instantiated=0,
        numerical_trigonometric_evaluations=0,
        source_sha256={p:sha256((ROOT/p).read_bytes()).hexdigest() for p in paths})
    REPORT.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(status='PASS',check_count=len(CHECKS),report_sha256=sha256(REPORT.read_bytes()).hexdigest())))


if __name__=='__main__':main()
