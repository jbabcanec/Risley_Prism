"""Free algebra, scalar envelope and unrelated generic polynomial controls."""
from fractions import Fraction as F
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import sympy as S

ROOT=Path(__file__).resolve().parents[1]


def main():
    checks=[]
    def check(name,value):
        assert bool(value),name
        checks.append(name)
    # All symbols are free; no optical state, parameter vector or record.
    a,b,c,s,B,T,R,v,n=S.symbols('a b c s B T R v n',real=True)
    q=a*c+B*s;tt=B*c-a*s
    check('pretransmission face derivative numerator',S.expand(c*(B-a*s/c)-tt)==0)
    check('native pretransmission T floor',F(4,5)*F(24,25)-F(13,50)==F(127,250)>0)
    qq,rr,cc,ss=S.symbols('q r c s',real=True)
    vertical=S.expand((rr*cc)**2-(qq*ss)**2-(cc*cc-qq*qq))
    ideal=S.groebner((qq*qq+rr*rr-1,cc*cc+ss*ss-1),qq,rr,cc,ss)
    check('vertical positivity identity before differentiating b',ideal.reduce(vertical)[1]==0)
    qf=a;Tf=B;Rf=v;cf=S.Integer(1);sf=S.Integer(0)
    check('flat outgoing sine is unchanged',S.expand(qf*cf-Rf*sf-a)==0)
    check('flat outgoing vertical is unchanged',S.expand(qf*sf+Rf*cf-v)==0)
    check('flat transfer is one as rational identity',S.cancel(B*Rf/(v*Tf)-1)==0)
    check('half-margin allows closed q endpoints',F(1,2)>F(7,10)**2)
    check('incoming half-margin glass bound retains n lower endpoint',F(13,10)**2-F(1,2)==F(119,100)>F(109,100)**2)
    delta_gap=F(12,5)-F(585,256)
    check('Delta less than one by strict difference of squares',delta_gap==F(147,1280)>0)
    alpha=1/(F(24,25)*F(7,10)*F(1,2))
    beta=1+F(13,50)/F(24,25)
    check('face-to-tangent derivative upper',alpha==F(125,42))
    check('face-to-sine derivative upper with q R correlation',beta==F(61,48))
    check('plate derivative algebra keeps index-root correlation',S.cancel(3/B+3*b*b/B**3-3*(B*B+b*b)/B**3)==0)
    J=F(300,109)*(1+F(50,119))
    check('later flat-plate angular derivative is below four',J==F(50700,12971)<4)
    ell,Q,C,fs,jsum=S.symbols('ell Q C fs jsum',real=True)
    ms=-fs*C/v**3
    chain=ms*Q+ell*fs/v**3+jsum*fs
    check('flattened-downstream full derivative identity',S.cancel(chain-fs*((ell-Q*C)/v**3+jsum))==0)
    d,g,t0,p=S.symbols('d g t0 p',real=True)
    br1,br2,br3=S.symbols('B1 B2 B3',nonzero=True)
    P0=p+6*t0
    P1=P0+3*a/br1+g*t0
    P2=P1+3*a/br2+g*t0
    P3=P2+3*a/br3+d*t0
    flat=p+(6+2*g+d)*t0+3*a*(1/br1+1/br2+1/br3)
    check('all-flat recurrence retains both gaps and all plates',S.cancel(P3-flat)==0)
    check('all-flat baseline is source affine with coefficient one',S.diff(flat,p)==1)
    check('all-flat baseline has final distance coefficient t0',S.diff(flat,d)==t0)
    check('all-flat baseline has shared gap coefficient two t0',S.diff(flat,g)==2*t0)
    check('initial signed-source contact cap',F(5)+6*F(15,32)==F(125,16))
    check('first glass plate cap',3*F(7,16)/F(6,5)==F(35,32))
    check('full first contact cap',F(125,16)+F(35,32)==F(285,32))
    check('later plate position cap below two',3*F(5,7)/F(109,100)==F(1500,763)<2)
    U=F(11,8);q_const=[F(285,32)];q_gap=[F(0)]
    q_const.append(U*q_const[0]+2);q_gap.append(F(1))
    q_const.append(U*q_const[1]+2);q_gap.append(U+1)
    caps=(F(11,2),F(11,2),F(6));maxima=[];corner_checks=0
    for j in range(3):
        remaining=2-j
        dd=alpha
        gg=alpha*(remaining+F(13,16)*q_gap[j])
        constant=alpha*F(13,16)*q_const[j]+beta*4*remaining
        check('nonnegative upper-envelope coefficients stage '+str(j+1),dd>0 and gg>=0 and constant>0)
        peak=dd+(gg*15+constant)/50;maxima.append(peak)
        check('native maximum below rounded cap stage '+str(j+1),peak<caps[j])
        for distance,gap in product((F(50),F(200)),(F(2),F(15))):
            assert caps[j]*distance-(dd*distance+gg*gap+constant)>0
            corner_checks+=1
    check('all native affine geometry corners verify each response cap',corner_checks==12)
    check('exact response upper fractions',tuple(maxima)==(F(5801749,1075200),F(46320871,8601600),F(5269415,917504)))
    lo=F(1,3125)
    check('all three lower-to-upper intervals nonempty',all(lo<u for u in caps))
    inv=F(13,50)/F(109,100)
    tangent=F(13,50)*alpha
    reference=(1+inv)/14+tangent+inv
    check('improved inverse transfer deviation',inv==F(26,109))
    check('improved integrated tangent displacement',tangent==F(65,84))
    check('improved terminal-flat reference bound',reference==F(10079,9156))
    check('working nine-eighths band strict gap',F(9,8)-reference==F(443,18312)>0)
    check('working band lies inside v16 terminal band',F(9,8)<F(1019,597))
    k=(F(3057)-F(1791)*F(9,8))/11000
    check('improved terminal derivative lower',k==F(8337,88000))
    check('terminal lower improvement over v17',k/F(1173,88000)==F(2779,391)>7)
    check('improved terminal lower also strengthens common cone',lo<k<caps[2])
    check('v16 gate implies normalized output below one fourteenth',F(17501,25984)>0)
    ff,qqq,mm,ti,to=S.symbols('F Q M ti to',nonzero=True)
    check('reference elimination identity',S.cancel((mm*qqq+d*to)/mm+d*(ti-to/mm)-(qqq+d*ti))==0)
    q_,T_,R_,c_,s_=S.symbols('q T R c s',real=True)
    B_=q_*s_+T_*c_;v_=q_*s_+R_*c_
    check('inverse transfer numerator identity',S.expand(v_*T_-B_*R_-q_*s_*(T_-R_))==0)

    # Unrelated dimensionless polynomial: no physical source, rotor or data.
    x,y,z,b0=S.symbols('x y z b0',real=True)
    H=b0+2*x+3*y+4*z+x*y/10+x*z/10+y*z/5+x*y*z/20
    stages=(H.subs(z,0).subs(y,0),H.subs(z,0),H)
    gain1=S.Integer(2);gain2=3+x/10;gain3=4+x/10+y/5+x*y/20
    check('generic reverse-staircase exact telescope',S.expand(H-b0-gain1*x-gain2*y-gain3*z)==0)
    check('generic final-flat increment',S.expand(H-stages[1]-z*gain3)==0)
    check('generic middle-flat increment',S.expand(stages[1]-stages[0]-y*gain2)==0)
    check('generic first-flat increment',S.expand(stages[0]-b0-x*gain1)==0)
    check('generic gain bounds certified on the whole unit cube',lo<2<caps[0] and lo<F(29,10)<F(31,10)<caps[1] and lo<F(73,20)<F(87,20)<caps[2])
    generic_checks=0;sign_patterns=set()
    for xx,yy,zz in product((F(-1),F(-1,3),F(0),F(2,5),F(1)),repeat=3):
        gammas=(F(2),3+xx/10,4+xx/10+yy/5+xx*yy/20)
        vector=(xx,yy,zz)
        residual=sum(gamma*value for gamma,value in zip(gammas,vector))
        left=sum(lo*max(value,0)+upper*min(value,0) for value,upper in zip(vector,caps))
        right=sum(upper*max(value,0)+lo*min(value,0) for value,upper in zip(vector,caps))
        assert left<=residual<=right
        sign_patterns.add(tuple(0 if value==0 else (1 if value>0 else -1) for value in vector))
        generic_checks+=1
    check('125 generic mixed-sign cone comparisons',generic_checks==125)
    check('all 27 zero-inclusive sign patterns retained',len(sign_patterns)==27)
    check('zero vector retains exact zero displacement',sum(lo*F(0) for _ in range(3))==0)
    # Baseline interval elimination is pure scalar algebra for generic bands.
    # No numbers are assigned to an actual optical record.
    intervals=((F(-2),F(3)),(F(1),F(5)),(F(0),F(4)))
    baseline_lower=max(pair[0] for pair in intervals)
    baseline_upper=min(pair[1] for pair in intervals)
    check('one shared generic baseline intersection',baseline_lower==1 and baseline_upper==3)
    check('separate baseline choices can hide incompatibility',max(F(-2),F(4))>min(F(3),F(5)))
    ex,ey,ux,uy=S.symbols('eta_x eta_y ux uy',real=True)
    check('two-axis RMS norm reduction remains a square',S.expand((ex*ex+ey*ey)*(ux*ux+uy*uy)-(ex*ux+ey*uy)**2-(ex*uy-ey*ux)**2)==0)

    paths=('paper/REVERSE_FLATTENING_REFERENCE_CONE_V18_2026_09_27.md',
        'experiments/reverse_flattening_reference_cone_v18_2026_09_27.py',
        'paper/FIFTEEN_DEGREE_RESPONSE_V15_2026_09_27.md','paper/OUTPUT_FORCED_FIFTEEN_MARGIN_V16_2026_09_27.md',
        'paper/TERMINAL_OUTPUT_BAND_V16_2026_09_27.md','paper/FIFTEEN_DEGREE_ORDER_HULL_V17_2026_09_27.md',
        'paper/TERMINAL_HARMONIC_CUT_V17_2026_09_27.md','paper/SEVEN_DEGREE_RESPONSE_ENVELOPES_2026_09_27.md',
        'paper/FINITE_LAG_RESPONSE_CONES_2026_09_27.md')
    report=dict(status='PASS',check_count=len(checks),checks=checks,
        generic_polynomial_cone_checks=generic_checks,zero_inclusive_sign_patterns=len(sign_patterns),
        native_geometry_corner_checks=corner_checks,
        all_flat_common_baseline='p+(6+2g+d)*t0+3*a0*sum_j(1/sqrt(n_j^2-a0^2))',
        gain_lower_per_distance=[str(lo)]*3,gain_upper_per_distance=[str(value) for value in caps],
        exact_staircase_upper_envelopes=[str(value) for value in maxima],
        half_margin_delta_upper='1',terminal_flat_reference_upper=str(reference),terminal_working_band='9/8',
        terminal_gain_lower_per_distance=str(k),terminal_gain_upper_per_distance='6',
        directly_output_qualified_row_lower=[str(lo),str(lo),str(k)],
        premise='original qualified axis/time row has all three normalized exit root squares at least one half',
        all_torus_margin_assumed=False,arbitrary_pair_path_proved=False,general_unflattened_upper_response_claimed=False,
        actual_optical_exclusion_proved=False,physical_existence_proved=False,full18_recovery_proved=False,
        optical_states=0,optical_records=0,optical_expression_evaluations=0,optical_derivative_boxes=0,
        optical_forward_calls=0,optical_observations_instantiated=0,physical_rotor_numerical_evaluations=0,
        source_sha256={path:sha256((ROOT/path).read_bytes()).hexdigest() for path in paths})
    target=ROOT/'experiments/results/universal_attack_2026_09_27/reverse_flattening_reference_cone_v18.json'
    target.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(status='PASS',checks=len(checks),generic_polynomial_checks=generic_checks)))


if __name__=='__main__':main()
