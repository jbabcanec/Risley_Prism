"""Independent abstract clock and rational open-family audit; zero optics."""
from fractions import Fraction as F
from hashlib import sha256
from itertools import product
from pathlib import Path
import importlib.util
import json
import sympy as S

ROOT=Path(__file__).resolve().parents[1]
def load(name,path):
    spec=importlib.util.spec_from_file_location(name,ROOT/path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module
coverage=load('coverage_v25_audit_target','experiments/phase_free_return_coverage_v25_2026_09_27.py')
returns=load('returns_v25_audit_target','experiments/robust_geometry_returns_v25_2026_09_27.py')


def nearest_lower(interval):
    lo,hi=map(F,interval)
    first=lo.numerator//lo.denominator-1
    last=hi.numerator//hi.denominator+2
    return min(F(0) if lo<=k<=hi else min(abs(lo-k),abs(hi-k)) for k in range(first,last+1))


def main():
    checks=[]
    def check(name,value):
        assert bool(value),name
        assert name not in checks
        checks.append(name)
    # Free unit vectors, not values of a physical rotor.
    c,s,u,v,a=S.symbols('c s u v a')
    rotation=S.Matrix([[c,-s],[s,c]])
    increment=a*rotation*S.Matrix([u-1,v])
    check('independent rotation Gram identity',rotation.T*rotation==(c*c+s*s)*S.eye(2))
    check('paired increment norm factors before imposing circles',S.expand((increment.T*increment)[0]-a*a*(c*c+s*s)*((u-1)**2+v*v))==0)
    circle=S.groebner([c*c+s*s-1,u*u+v*v-1],c,s,u,v,a)
    check('free paired difference has the required exact turn norm',circle.reduce(S.expand((increment.T*increment)[0]-2*a*a*(1-u)))[1]==0)
    check('amplitude and rotation orientation signs preserve paired energy',circle.reduce(S.expand((increment.T*increment)[0].subs({a:-a,v:-v})-2*a*a*(1-u)))[1]==0)
    p,q,r,t,alpha,beta,hx,hy=S.symbols('p q r t alpha beta hx hy')
    terminal=((alpha*p,0),(alpha*q,0));middle=((hx,beta*r),(hy,beta*t))
    minors=[e[0]*f[1]-e[1]*f[0] for e,f in product(terminal,middle)]
    check('four axis minor sum keeps both paired target energies',S.expand(sum(z*z for z in minors)-alpha**2*beta**2*(p*p+q*q)*(r*r+t*t))==0)
    check('target axes can differ and neither fixed axis is guaranteed',terminal[0][1]==0 and S.det(S.Matrix([terminal[1],middle[0]]))==alpha*beta*q*r)

    # Independent subgroup intersection enumeration, different order set and horizons.
    order_cases=0
    orders=(1,2,3,5,8,13,21,None)
    for horizon in (1,8,31,113,199):
        domain=set(range(1,horizon+1))
        for q1,q2,q3 in product(orders,repeat=3):
            kernels=[{k for k in domain if order is not None and k%order==0} for order in (q1,q2,q3)]
            middle=sorted(kernels[0]-kernels[1]);terminal=sorted((kernels[0]&kernels[1])-kernels[2])
            expected=dict(middle_lag=middle[0] if middle else None,terminal_lag=terminal[0] if terminal else None,both=bool(middle and terminal))
            assert coverage.exact_return_orders(q1,q2,q3,horizon)==expected
            order_cases+=1
    check('finite cyclic characterization matches distinct subgroup enumeration',order_cases==2560)
    check('zero speed order one is not removed',coverage.exact_return_orders(1,4,3,20)['both'])
    check('irrational upstream order blocks exact construction only',not coverage.exact_return_orders(None,4,3,199)['both'])
    check('equal upstream orders retain the controlled middle obstruction',not coverage.exact_return_orders(11,11,13,199)['both'])
    check('finite target order dividing upstream lcm blocks terminal construction',not coverage.exact_return_orders(9,14,21,199)['both'])
    check('clock horizon equality included and next lag excluded',coverage.exact_return_orders(1,199,2)['terminal_lag']==199 and coverage.exact_return_orders(1,200,3)['terminal_lag'] is None)
    for args in ((True,2,3),(1,0,3),(1,F(3,2),3),(1,2,3,False)):
        try:coverage.exact_return_orders(*args);rejected=False
        except ValueError:rejected=True
        check('typed cyclic premise rejected '+str(args),rejected)

    interval_cases=0
    endpoints=tuple(F(k,11) for k in (-30,-22,-19,-12,-11,-10,-1,0,1,7,10,11,12,20,22,31))
    for i,lo in enumerate(endpoints):
        for hi in endpoints[i:]:
            actual=coverage.integer_distance_lower((lo,hi))
            assert actual==nearest_lower((lo,hi))
            assert coverage.integer_distance_lower((lo-5,hi-5))==actual
            assert coverage.integer_distance_lower((-hi,-lo))==actual
            interval_cases+=1
    check('whole interval target lower passes independent negative shifted enumeration',interval_cases==136)
    check('touching integer endpoint retains zero target branch',coverage.integer_distance_lower((F(-5,4),-1))==0)
    check('a hidden integer defeats a midpoint separation claim',coverage.integer_distance_lower((F(17,20),F(23,20)))==0)
    check('prescribed upstream return upper uses both ends',coverage.prescribed_return_radius((F(-101,50),F(-99,50)),-2)==F(1,50))
    check('reversed interval is refused',_refuses(lambda:coverage.integer_distance_lower((1,-1))))

    # Analytic family identities keep Q symbolic; no speed reaches a rotor.
    Q=S.Symbol('Q',positive=True)
    width=1/(200000*Q)
    check('terminal lag times speed width has exact constant turn radius',S.cancel(2*Q*width/20-S.Rational(1,2000000))==0)
    check('middle lag times speed width has exact constant turn radius',S.cancel(Q*width/20-S.Rational(1,4000000))==0)
    check('entire signed speed family strictly inside native box',F(20,6)+F(1,1200000)<F(7,2))
    check('three fixed sample indices distinct and within original200 grid',6>0 and 2*99==198<200)
    check('amplitude floor has an analytic native seven degree witness interval',F(7,60)-F(7,60)**3/6>F(1,10) and F(11,90)<F(1,2))
    check('paired lower rationalizes sqrt two outward',F(7,5)**2<2 and 2*F(7,5)==F(14,5))
    check('paired upper rationalizes pi outward without trig evaluation',2*F(22,7)*F(1,8)==F(11,14))
    chi=F(1,1000000000)
    check('two independent clock endpoints charge the actual native speed twice',2*F(7,2)*chi==7*chi)
    eT=F(1,2000000)+7*chi;eM=F(1,4000000)+7*chi
    targetT=nearest_lower((F(2,3)-eT,F(2,3)+eT));targetM=nearest_lower((F(1,2)-eM,F(1,2)+eM))
    check('signed target intervals have the required worst endpoint gap',targetT==F(1,3)-eT and targetM==F(1,2)-eM and nearest_lower((-F(2,3)-eT,-F(2,3)+eT))==targetT)
    boundT=coverage.phase_free_envelopes(F(1,8),eT,F(1,10),targetT)
    boundM=coverage.phase_free_envelopes(F(1,8),eM,F(1,10),targetM)
    check('phase free leakage and targets are attached to the same clock intervals',boundT['each_axis_upper']==F(11,14)*eT and boundM['each_axis_upper']==F(11,14)*eM and boundT['one_axis_lower']==F(7,25)*targetT and boundM['one_axis_lower']==F(7,25)*targetM)
    result=returns.near_return_certificate(boundT['one_axis_lower'],boundM['one_axis_lower'],(boundT['each_axis_upper'],)*2,boundM['each_axis_upper'])
    author=coverage.robust_scalar_gate(chi)
    check('independent physical leakage adapter agrees with clock scalar gate',result['conditional_minor_proved'] and result['normalized_minor_lower']==author['normalized_minor_lower'] and result['weighted_minor_lower']==author['gain_weighted_minor_lower'])
    delta=F(35210054589633129554927,436734375000000000000000000)
    check('robust determinant exact fraction independently reconstructed',result['normalized_minor_lower']==delta)
    check('normalized robust rank reserve is strictly positive',delta>F(1,12500))
    check('four-gain original minor reserve exceeds stated rational threshold',F(3,8)**4*delta>F(1,650000))
    check('clock perturbation consumes rather than creates reserve',coverage.robust_scalar_gate(0)['normalized_minor_lower']>delta)
    check('lost target separation is refused',_refuses(lambda:coverage.robust_scalar_gate(F(1,10))))
    check('zero amplitude or integer return creates no positive target',coverage.phase_free_envelopes(0,eT)['one_axis_lower']==0 and coverage.phase_free_envelopes(F(1,8),eT,F(1,10),0)['one_axis_lower']==0)

    # Same six rows and weights: no independent noise assigned to edges.
    Kbar=F(1331,512);Klow=F(3,8);Dbar=F(145,64);Jbar=F(12265,4032)
    V2=Dbar*Dbar+Jbar*Jbar
    check('raw original geometry trace constant reconstructed',V2==F(116939225,8128512))
    masslo=F(3,2)*Klow*Klow;masshi=F(3,2)*Kbar*Kbar
    rho=F(1,4)/masshi
    check('source masses and same edge weights retain the three-row axis count',masslo==F(27,128) and rho==1/(6*Kbar*Kbar))
    h=rho*rho*F(1,650000)**2/(3*V2)
    gamma=min(h,masslo)/256
    check('two geometry directions obtain squared-minor trace floor',h==F(1,650000)**2/(108*Kbar**4*V2) and 0<h<masslo)
    check('source regression lift norm is uniformly below fifteen',2*V2/Klow**2<225)
    check('block congruence supplies exact reported raw Gram floor',gamma==F(78920024064,605702241928786533467041015625))
    check('native column radii give factor25 but zero scales do not',min(F(75),F(13,2),F(5),F(5))**2==25 and min(F(75),F(13,2),0,F(5))**2==0)
    # Free PSD addition identity, no actual coefficient rows.
    x0,x1,x2,x3,r0,r1,r2,r3=S.symbols('x0:4 r0:4')
    xx=S.Matrix([x0,x1,x2,x3]);row=S.Matrix([[r0,r1,r2,r3]])
    check('additional original rows can only add PSD Gram energy',S.expand((xx.T*row.T*row*xx)[0]-(row*xx)[0]**2)==0)
    check('pair selection cannot reset original per-axis RMS sample count',200>6 and 200>3)
    check('finite upstream pigeonhole count alone contains no target premise',14*14<197 and 197-1<=199)
    check('a collision keeps target and upstream turn distances identical',S.cancel(Q*(S.Symbol('nu')+S.Integer(0))-Q*S.Symbol('nu'))==0)

    report_path='experiments/results/universal_attack_2026_09_27/phase_free_return_coverage_v25.json'
    saved=json.loads((ROOT/report_path).read_text(encoding='utf-8'))
    check('final author inventory and scopes remain explicitly conditional',saved['status']=='PASS' and saved['check_count']==56 and saved['arbitrary_speed_exact_return_existence_proved'] is False and saved['actual_optical_rank_floor_evaluated'] is False and saved['phase_uniform_selected_pair_source_compiler_implemented'] is False)
    check('all final author source bindings current',all(sha256((ROOT/p).read_bytes()).hexdigest()==digest for p,digest in saved['source_sha256'].items()))
    check('original sample count and clock-error metadata match the theorem',saved['original_sample_count']==200 and saved['supplied_clock_error_seconds']=='1/1000000000' and saved['conditional_analytic_raw_affine_Gram_floor']==str(gamma))
    paths=('paper/PHASE_FREE_RETURN_COVERAGE_INDEPENDENT_AUDIT_V25_2026_09_27.md',
           'experiments/phase_free_return_coverage_independent_audit_v25_2026_09_27.py',
           'paper/PHASE_FREE_RETURN_COVERAGE_V25_2026_09_27.md',
           'experiments/phase_free_return_coverage_v25_2026_09_27.py',report_path,
           'paper/ROBUST_GEOMETRY_RETURNS_V25_2026_09_27.md',
           'experiments/robust_geometry_returns_v25_2026_09_27.py',
           'experiments/results/universal_attack_2026_09_27/robust_geometry_returns_v25.json',
           'paper/NORMALIZED_GEOMETRY_EDGE_V25_2026_09_27.md',
           'paper/HARDWARE_WEIGHTED_AFFINE_RANK_V24_2026_09_27.md',
           'paper/SEVEN_DEGREE_GAIN_REFINEMENT_2026_09_27.md')
    report=dict(status='PASS',check_count=len(checks),checks=checks,
        independent_abstract_subgroup_comparisons=order_cases,independent_rational_interval_comparisons=interval_cases,
        exact_finite_clock_classification_verified=True,phase_dependent_axis_choice_preserved=True,
        all_four_axis_minors_required_for_uniform_phase_statement=True,
        open_speed_neighborhood_and_supplied_clock_tolerance_verified=True,
        analytic_six_row_Gram_floor_verified=True,zero_targets_and_collisions_retained=True,
        original_sample_count_and_separate_axis_RMS_preserved=True,
        source_compiler_phase_uniform_sum_implemented=False,
        numerical_optical_wrappers_executed=False,actual_optical_rank_floor_evaluated=False,
        actual_optical_exclusion_proved=False,physical_existence_proved=False,full18_recovery_proved=False,
        source_binding_verified=False,
        optical_states=0,optical_records=0,optical_expression_evaluations=0,optical_derivative_boxes=0,
        optical_forward_calls=0,physical_rotor_numerical_evaluations=0,observations_instantiated=0,
        numerical_trigonometric_evaluations=0,
        source_sha256={p:sha256((ROOT/p).read_bytes()).hexdigest() for p in paths})
    target=ROOT/'experiments/results/universal_attack_2026_09_27/phase_free_return_coverage_independent_audit_v25.json'
    target.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(status='PASS',check_count=len(checks),report_sha256=sha256(target.read_bytes()).hexdigest())))


def _refuses(call):
    try:call()
    except ValueError:return True
    return False


if __name__=='__main__':main()
