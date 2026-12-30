"""Free symbolic and scalar-envelope v16 controls. No optical API import.

No optical point, record, observation, DAG or derivative is evaluated.
The numerical constants below are proof envelopes, not physical states.
"""
from fractions import Fraction as F
from itertools import product
from pathlib import Path
import hashlib
import json

import sympy as sp

ROOT=Path(__file__).resolve().parents[1]


def main():
    checks=[]

    def check(name,value):
        assert bool(value),name
        checks.append(name)

    def zero(name,expression):
        check(name,sp.cancel(expression)==0)

    # Free canonical identities. No numerical direction or parameter is assigned.
    q,T,R,c,s=sp.symbols('q T R c s',nonzero=True)
    a=q*c-T*s;B=q*s+T*c;b=q*c-R*s;v=q*s+R*c
    Delta=T-R;M=B*R/(v*T)
    circle=sp.groebner([c*c+s*s-1,q*q+R*R-1],c,q,s,R,T,domain=sp.EX)

    def circle_zero(name,expression):
        numerator=sp.cancel(expression).as_numer_denom()[0]
        check(name,circle.reduce(sp.expand(numerator))[1]==0)

    circle_zero('inverse and forward air rotation',a*c+B*s-q)
    circle_zero('glass normal identity',B*c-a*s-T)
    circle_zero('outgoing direction is unit',b*b+v*v-1)
    zero('exact reduced gain minus one',M-1+q*s*Delta/(v*T))
    zero('exact sine deflection',b-a-s*Delta)
    zero('global Delta square comparison',(T*T-R*R)-Delta**2-2*R*Delta)
    circle_zero('forward vertical sign square identity',(R*c)**2-(q*s)**2-(c*c-q*q))
    circle_zero('positive incoming monotonicity',c-a*s/B-T/B)
    circle_zero('positive face monotonicity',B-a*s/c-T/c)
    circle_zero('old source-angular reciprocity',M*(c+s*q/R)*T/B-1)
    fs=v*Delta/(c*R)
    circle_zero('face-sine derivative',T-q*s/c+s*q*T/(c*R)-R-fs)
    n=sp.symbols('n',positive=True)
    fn=(c+s*q/R)*n*s/B
    zero('index derivative sign after fixing negative face',fn-v*n*s/(B*R))
    Ma=M*(-a/B**2-q*T/(B*R**2)+b*T/(B*R*v)+q/(B*T))
    D=-M*Ma*v**3
    JD=c-b*s*(q*q+T*T)*R*R/(B*T*T)
    circle_zero('new incoming output coefficient identity',1+(b/v)*D/M-(v/R)*JD)
    ax,nx,qx=sp.symbols('ax nx qx')
    zero('T squared at least n squared R squared',nx**2-qx**2-nx**2*(1-qx**2)-qx**2*(nx**2-1))
    check('incoming output coefficient floor',F(24,25)-F(13,50)/F(4,5)==F(127,200)>0)

    # All native and trigonometric comparisons are exact rational/surd algebra.
    nu=F(1801,1000);U=F(11,8);nh=F(29,16);hmax=F(13,50)
    check('native binary lower glass endpoint retained',F(1.3)>F(13,10))
    check('native binary upper glass endpoint retained',F(1.8)<nu<nh)
    check('whole-native Delta upper comparison',nu**2-1<F(3,2)**2)
    check('whole-native glass lower comparison',F(13,10)**2-1>F(4,5)**2)
    check('first-prism glass lower comparison',F(13,10)**2-F(7,16)**2>F(6,5)**2)
    h=(sp.sqrt(6)-sp.sqrt(2))/4
    ch=(sp.sqrt(6)+sp.sqrt(2))/4
    check('exact physical sine and cosine unit relation',sp.simplify(h*h+ch*ch-1)==0)
    check('fifteen-degree sine exceeds one quarter',F(3)<F(7,4)**2)
    check('fifteen-degree sine below thirteen fiftieths',1081**2<3*625**2)
    check('fifteen-degree cosine lower comparison',1-hmax**2>F(193,200)**2)
    check('failing-stage exact outgoing half-angle',sp.simplify((ch-h)/sp.sqrt(2)-sp.Rational(1,2))==0)
    check('native initial beam half margin',F(7,16)**2<F(1,2))
    check('first-failure q lower rational bound',F(70,99)**2<F(1,2))
    check('first-failure T upper bound',nu**2-F(1,2)<F(83,50)**2)
    incoming_bad=F(70,99)*F(193,200)-F(83,50)*hmax
    check('first-failure incoming bound exact',incoming_bad==F(31027,123750)>F(1,4))
    check('first-failure outgoing slope floor',F(4,7)**2<F(1,3))
    check('whole-face pretransmission normal positive',F(4,5)*F(24,25)-hmax==F(127,250)>0)

    # Complete monotone scalar envelope comparisons after a failing stage.
    check('first downstream envelope glass lower root',nu**2-F(1,2)**2>F(17,10)**2)
    q1_lower=F(1,2)*F(193,200)-nu*hmax
    q1_upper=F(1,2)-F(17,10)*F(1,4)
    check('first downstream q lower envelope positive',q1_lower==F(89,6250)>0)
    check('first downstream q upper envelope',q1_upper==F(3,40)<1)
    check('first downstream root lower envelope',1-q1_upper**2>F(997,1000)**2)
    delta1=nu-F(997,1000)
    check('first downstream Delta envelope',delta1==F(201,250)>0)
    b1_lower=F(1,2)-hmax*delta1
    check('first downstream output envelope',b1_lower==F(3637,12500)>F(2,7))
    check('second downstream glass lower root',nu**2-F(2,7)**2>F(7,4)**2)
    q2_lower=F(2,7)*F(193,200)-nu*hmax
    q2_upper=F(2,7)-F(7,4)*F(1,4)
    check('second downstream q lower envelope',q2_lower==F(-67391,350000)>-F(39,200))
    check('second downstream q upper envelope negative',q2_upper==-F(17,112)<0)
    check('second downstream root lower envelope',1-F(39,200)**2>F(49,50)**2)
    delta2=nu-F(49,50)
    check('second downstream Delta envelope',delta2==F(821,1000)>0)
    b2_lower=F(2,7)-hmax*delta2
    check('second downstream output envelope',b2_lower>F(1,14))
    check('backward input sine floor',F(1,4)-hmax*F(3,2)==-F(7,50))
    check('negative input tangent comparison',1-F(7,50)**2>F(49,50)**2)
    check('negative input tangent exact envelope',F(7,50)/F(49,50)==F(1,7))
    check('negative glass displacement exact envelope',3*F(7,50)/F(4,5)==F(21,40))
    check('full signed initial contact-position envelope',5+6*F(15,32)+3*F(7,16)/F(6,5)==F(285,32))

    # Native signed-source lower chains: these are bounds, not ray positions.
    case1={}
    case1['Q1']=-F(7,2)+F(12,29)
    case1['P1']=case1['Q1']+F(8,7)
    case1['Q2']=case1['P1']+F(24,29)
    case1['P2']=U*case1['Q2']+F(4,7)
    case1['Q3']=case1['P2']+F(96,203)
    case1['F_floor']=U*case1['Q3']+F(50,14)
    expected1={'Q1':F(-179,58),'P1':F(-789,406),'Q2':F(-453,406),
               'P2':F(-3127,3248),'Q3':F(-1591,3248),'F_floor':F(10757,3712)}
    for key,value in case1.items():
        check(f'first-failure1 exact {key} envelope',value==expected1[key])
    case2={}
    case2['Q1']=-5-F(6,7)-F(21,40)
    case2['P1']=U*case2['Q1']+F(1,2)
    case2['Q2']=case2['P1']+F(12,29)
    case2['P2']=case2['Q2']+F(8,7)
    case2['Q3']=case2['P2']+F(24,29)
    case2['F_floor']=U*case2['Q3']+F(100,7)
    expected2={'Q1':F(-1787,280),'P1':F(-18537,2240),'Q2':F(-510693,64960),
               'P2':F(-436453,64960),'Q3':F(-382693,64960),'F_floor':F(3214377,519680)}
    for key,value in case2.items():
        check(f'first-failure2 exact {key} envelope',value==expected2[key])
    case3={}
    case3['shared_gap_coefficient']=F(1,4)-U/7
    case3['Q3']=-U*(U*F(285,32)+F(21,40))+2*case3['shared_gap_coefficient']+F(12,29)
    case3['F_floor']=case3['Q3']+F(200,7)
    check('first-failure3 shared-gap coefficient positive',case3['shared_gap_coefficient']==F(3,56)>0)
    check('first-failure3 uniform negative contact bound',case3['Q3']==F(-35419971,2078720)<0)
    check('first-failure3 final output floor',case3['F_floor']==F(23972029,2078720))
    for label,case in [('first',case1),('second',case2)]:
        for key in ('Q1','Q2','Q3'):
            check(f'{label} chain {key} negative before signed product',case[key]<0)
    Bstar=F(10757,3712)
    check('first output floor is the global minimum',0<Bstar<min(case2['F_floor'],case3['F_floor']))
    check('optional simple observable band two is retained',2<Bstar)
    dd_extra=sp.symbols('distance_minus_fifty',nonnegative=True)
    case_affine=[sp.Rational(Bstar.numerator,Bstar.denominator)+dd_extra/14,
                 sp.Rational(case2['F_floor'].numerator,case2['F_floor'].denominator)+2*dd_extra/7,
                 sp.Rational(case3['F_floor'].numerator,case3['F_floor'].denominator)+4*dd_extra/7]
    check('distance-band exact constant',Bstar-F(50,14)==-F(17501,25984))
    check('failed-margin distance-branch exact constant',14*F(17501,25984)==F(17501,1856))
    for i in (1,2):
        difference=sp.Poly(case_affine[i]-case_affine[0],dd_extra)
        check(f'first-failure1 distance band below stage{i+1} for all native distances',
              difference.nth(0)>0 and difference.nth(1)>0 and difference.degree()==1)
    check('candidate lower-distance gate monotone',sp.diff(case_affine[0],dd_extra)==sp.Rational(1,14)>0)

    # Formal full-chain geometry/source algebra, with no actual optical input.
    m=sp.symbols('M1:4',positive=True)
    z=sp.symbols('z1:4')  # formal glass displacement terms
    air=sp.symbols('t1:4')
    gg,dd,p0=sp.symbols('gap distance p0')
    expr=p0
    for i in range(3):
        expr=m[i]*(expr+z[i])+(gg if i<2 else dd)*air[i]
    zero('same gap coefficient retained exactly',sp.diff(expr,gg)-m[2]*(m[1]*air[0]+air[1]))
    zero('final distance coefficient retained exactly',sp.diff(expr,dd)-air[2])
    zero('exact source-affine coefficient',sp.diff(expr,p0)-sp.prod(m))
    source_normalized=p0
    prefix=sp.S.One
    for i in range(3):
        source_normalized+=z[i]/prefix
        prefix*=m[i]
        source_normalized+=(gg if i<2 else dd)*air[i]/prefix
    zero('all three contact positions eliminated in F over G',expr/sp.prod(m)-source_normalized)
    gx,fx,Gx,Fx=sp.symbols('gprime fprime G F',nonzero=True)
    zero('exact output derivative decomposition',Gx*(fx/Gx-Fx*gx/Gx**2)+Fx*gx/Gx-fx)

    # Generic signed interval multiplication controls, including actual positive
    # Q above a negative lower bound. These are unrelated to optical states.
    generic_checks=0
    for bound,upper,actual in product((F(-3),F(-1,2)),(F(1),F(11,8)),(F(1,5),F(3,5),F(1))):
        gain=upper*actual
        for value in (bound,bound/2,F(0),F(2)):
            assert gain*value>=upper*bound
            generic_checks+=1
    check('48 generic signed-product comparisons include zero and positive contacts',generic_checks==48)
    # A free proof slack: B-|F| >= B-(|y|+eps), without assigning y or F.
    band,abs_y,eps,triangle_slack=sp.symbols('band abs_y eps triangle_slack')
    abs_F=abs_y+eps-triangle_slack
    zero('data gate triangle-slack identity',band-abs_F-(band-abs_y-eps)-triangle_slack)

    paths=[
        'paper/OUTPUT_FORCED_FIFTEEN_MARGIN_V16_2026_09_27.md',
        'experiments/output_forced_fifteen_margin_v16_2026_09_27.py',
        'paper/FIFTEEN_DEGREE_RESPONSE_V15_2026_09_27.md',
        'paper/OUTPUT_TRANSMISSION_MARGINS_2026_09_27.md',
        'paper/OUTPUT_TRANSMISSION_REFINEMENT_2026_09_27.md',
        'paper/ATTACK_OPTICAL_SEPARATORS_2026_09_17.md',
        'paper/QUANTITATIVE_ADMISSIBILITY_CHART_2026_09_23.md',
        'paper/SEVEN_DEGREE_RESPONSE_RATIOS_2026_09_27.md',
        'paper/UNIVERSAL_TRANSFER_GAIN_INDEPENDENT_AUDIT_2026_09_27.md',
    ]
    report={
        'status':'PASS','checks':len(checks),'check_names':checks,
        'scope':'Free symbolic identities, exact whole-domain scalar envelopes and generic signed products only.',
        'optical_states':0,'optical_records':0,'optical_expression_evaluations':0,
        'optical_derivative_boxes':0,'optical_forward_calls':0,'optical_observations_instantiated':0,
        'physical_wedge_cap_degrees':15,'output_band':str(Bstar),
        'distance_dependent_output_band':'d/14-17501/25984',
        'failed_half_margin_necessary_distance_branch':'d<14*r+17501/1856',
        'unknown_distance_is_not_recovered':True,
        'forced_normalized_exit_root_square_margin':'1/2',
        'scope_per_axis_per_row':True,'all_native18_priors_retained':True,
        'margin_is_data_derived_not_assumed':True,
        'case1_envelopes':{k:str(v) for k,v in case1.items()},
        'case2_envelopes':{k:str(v) for k,v in case2.items()},
        'case3_envelopes':{k:str(v) for k,v in case3.items()},
        'response_ratio_floor_on_compatible_rows':'1/625','source_gain_floor_on_compatible_rows':'1/5',
        'selected_rows_need_separate_sign_coverage':True,
        'conditional_inner_inverse_requires_same13_outer_coordinates':True,
        'all_transmitted_fifteen_degree_inverse_proved':False,'blind_full18_recovery_proved':False,
        'closed_only_witness_claimed_physical':False,'generic_signed_products':generic_checks,
        'sources':{p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in paths},
    }
    destination=ROOT/'experiments/results/universal_attack_2026_09_27/output_forced_fifteen_margin_v16.json'
    destination.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'status':'PASS','checks':len(checks),'report':str(destination)}))


if __name__=='__main__':
    main()
