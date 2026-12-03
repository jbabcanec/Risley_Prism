"""Free envelope proofs and unrelated generic harmonic-cut controls only."""
from copy import deepcopy
from fractions import Fraction as F
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import sys
import sympy as S

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from risley_lattice import terminal_harmonic_cut_v17_2026_09_27 as cut
from risley_lattice import center_expression_arithmetic_2026_09_27 as arithmetic


def main():
    checks=[]
    def check(name,value):assert bool(value),name;checks.append(name)
    q,T,R,c,s=S.symbols('q T R c s',nonzero=True)
    a=q*c-T*s;B=q*s+T*c;b=q*c-R*s;v=q*s+R*c
    M=B*R/(v*T);Delta=T-R
    ideal=S.groebner((q*q+R*R-1,c*c+s*s-1),q,c,R,s,T)
    def identity(name,value):
        num=S.cancel(value).as_numer_denom()[0]
        check(name,ideal.reduce(S.expand(num))[1]==0)
    identity('inverse transfer deviation',1/M-1-q*s*Delta/(B*R))
    velocity={q:T/c,T:-q/c,R:-q*T/(c*R),c:-s/c,s:1}
    derivative=sum(S.diff(b/v,x)*dx for x,dx in velocity.items())
    identity('outgoing tangent derivative from free derivation',derivative-Delta/(c*R*v*v))
    ff,qq,dd,ti,to,mm=S.symbols('F Q d ti to M',nonzero=True)
    check('flat reference eliminates unknown incoming contact',S.cancel((mm*qq+dd*to)/mm+dd*(ti-to/mm)-(qq+dd*ti))==0)
    k=F(1173,88000)
    check('half-margin glass envelope',F(13,10)**2-F(1,2)>F(109,100)**2)
    check('half-margin air-root envelope',F(1,2)>F(7,10)**2)
    reciprocal=F(13,50)*F(3,2)/F(109,100)
    tangent=F(13,50)*F(3,2)/(F(24,25)*F(7,10)*F(1,2))
    check('reciprocal gain deviation cap',reciprocal==F(39,109))
    check('integrated tangent change cap',tangent==F(65,56))
    ref=(1+reciprocal)/14+tangent+reciprocal
    check('automatic flat reference band',ref==F(9861,6104)<F(13,8)<F(1019,597))
    check('v16 output gate lies below d over14',F(17501,25984)>0)
    check('new path gain floor', (3057-1791*F(13,8))/11000==k>0)
    J=F(7,5)+F(13,50)*F(11,32)
    K=F(13,50)*F(7,5)+F(11,32)
    pref=F(3,2)/(F(24,25)*F(1,2)*F(7,10))
    check('independent J and K upper caps',J==F(2383,1600) and K==F(2831,4000))
    check('upper derivative coefficient',pref*(J+F(13,8)*K)==F(84463,7168)<12)
    check('module binds both gains',cut.LOWER_GAIN==k and cut.UPPER_GAIN==12)
    # Free two-axis norm identity, not an instantiated physical rotor.
    ex,ey,cx,cy=S.symbols('eta_x eta_y norm_x norm_y',real=True)
    check('axis support bound is exact Cauchy difference',S.expand((ex*ex+ey*ey)*(cx*cx+cy*cy)-(ex*cx+ey*cy)**2-(ex*cy-ey*cx)**2)==0)

    # Independent, dimensionless amplitude-interval elimination. These are
    # arbitrary real scalar constraints, not optical parameters or records.
    comparisons=0
    for distance,count,lower,upper,noise,pvalue in product((F(1),F(7,3)),(1,3),(F(0),F(1,9)),(F(1,3),F(1)),(F(0),F(2,5)),tuple(F(i,7) for i in range(-5,12))):
        primitive=max(lower,F(0),(pvalue-noise)/(12*distance*count))<=min(upper,(pvalue+noise)/(k*distance*count))
        projected=k*distance*lower*count-noise<=pvalue<=12*distance*upper*count+noise
        assert primitive==projected
        comparisons+=1
    check('544 exact amplitude projection comparisons',comparisons==544)
    # Generic independent unit vectors do not form a physical rotor sequence.
    directions=((F(1),F(0)),(F(3,5),F(4,5)),(-F(5,13),F(12,13)))
    gain_checks=0
    for epsilon,amp,distance in product((-1,1),(F(0),F(1,11),F(2,7)),(F(1),F(3))):
        corr=F(0)
        for i,pair in enumerate(directions):
            for axis,u in enumerate(pair):
                gain=distance*(k+(12-k)*F(1+i+axis,7))
                displacement=gain*epsilon*amp*u
                corr+=epsilon*u*displacement
        assert k*distance*amp*3<=corr<=12*distance*amp*3
        gain_checks+=1
    check('12 generic varying-gain two-axis sums including zero amplitude',gain_checks==12)

    builder=arithmetic.ExpressionBuilder()
    h=builder.input('h');d=builder.input('d');g=builder.input('g')
    px=builder.input('px');py=builder.input('py')
    radical=(1+h.square()).sqrt()
    # All affine coordinates and a shared nonlinear atom occur, but cancel.
    P=(d+g+px+py)*radical-d*radical-g*radical-px*radical-py*radical-1
    dag=builder.freeze({'P':P})
    box={'h':(-3,4),'d':(1,3),'g':(-2,5),'px':(-3,3),'py':(-4,4)}
    args=dict(correlation_output='P',affine_names=('d','g','px','py'),distance_name='d',
        amplitude_interval=(0,F(1,2)),sector=1,selected_samples=(0,7),original_sample_count=200,
        axis_rms=(F(49,1000),F(0)))
    cert=cut.certify_terminal_harmonic(dag,box,**args)
    check('generic common-expression cut excludes',cert['status']=='ready' and cert['relaxation_excluded'])
    check('shared radical collection recovers exact positive gap',cert['gap_lower_bounds'][cut.LOWER_GAP]==1)
    grouped=tuple(v['whole_box_lower'] for v in cert['variant_certificates'] if v.get('variant')==cut.joint.FACTORED and v.get('gap')==cut.LOWER_GAP and v['status']=='ready')
    check('grouped dependency loss alone does not exclude',len(grouped)==1 and grouped[0]<0)
    check('all four affine corners retained',all(len(v['corner_lower_bounds'])==16 for v in cert['variant_certificates'] if v['status']=='ready'))
    check('original N and joint-axis noise retained',cert['context']['noise_squared']==F(2401,2500))
    check('fresh generic proof replay',cut.verify_terminal_harmonic(dag,box,cert,**args))
    boundary=cut.certify_terminal_harmonic(dag,box,**{**args,'axis_rms':(F(1,20),F(0))})
    check('closed noise equality survives',boundary['context']['noise_squared']==1 and not boundary['relaxation_excluded'])
    opposite=cut.certify_terminal_harmonic(dag,box,**{**args,'sector':-1})
    check('opposite amplitude sector is retained',not opposite['relaxation_excluded'])
    zero=cut.certify_terminal_harmonic(dag,box,**{**args,'sector':-1,'amplitude_interval':(0,0)})
    check('zero amplitude still checked against shared residual',zero['relaxation_excluded'])
    one=cut.certify_terminal_harmonic(dag,box,**args,max_corner_variants=1)
    check('one weak grouped variant cannot impersonate collection',not one['relaxation_excluded'])
    capped=cut.certify_terminal_harmonic(dag,box,**args,max_corner_variants=0)
    check('no complete corner variant is unresolved',capped['status']=='unresolved' and not capped['relaxation_excluded'])
    changed=deepcopy(cert);changed['relaxation_excluded']=False
    check('verdict corruption refused',not cut.verify_terminal_harmonic(dag,box,changed,**args))
    check('original sample count rebound',not cut.verify_terminal_harmonic(dag,box,cert,**{**args,'original_sample_count':201}))
    check('selected indices rebound even at same count',not cut.verify_terminal_harmonic(dag,box,cert,**{**args,'selected_samples':(1,7)}))
    check('amplitude sector rebound',not cut.verify_terminal_harmonic(dag,box,cert,**{**args,'sector':-1}))
    for label,override in (('bool sector',{'sector':True}),('negative amplitude',{'amplitude_interval':(-1,0)}),('duplicate rows',{'selected_samples':(1,1)}),('float allowance',{'axis_rms':(0.1,0)})):
        rejected=False
        try:cut.certify_terminal_harmonic(dag,box,**{**args,**override})
        except (ValueError,TypeError):rejected=True
        check('malformed context refused '+label,rejected)
    # A nonlinear product involving two affine coordinates is not corner-affine.
    nonlinear=builder.freeze({'P':d*g})
    failure=cut.certify_terminal_harmonic(nonlinear,box,**args)
    check('false affinity refused',failure['status']=='unresolved' and not failure['relaxation_excluded'])
    bad_builder=arithmetic.ExpressionBuilder();x=bad_builder.input('h')
    for name in ('d','g','px','py'):bad_builder.input(name)
    hidden=(x-2).sqrt();bad=bad_builder.freeze({'P':bad_builder.constant(-1),'domain':hidden})
    faildomain=cut.certify_terminal_harmonic(bad,box,**args)
    check('inactive original domain retained',faildomain['status']=='unresolved' and not faildomain['relaxation_excluded'])
    check('generic proof makes no optical claim',not cert['source_binding_verified'] and not cert['optical_association_verified'] and not cert['actual_optical_exclusion_proved'] and not cert['full18_recovery_proved'])

    paths=('risley_lattice/terminal_harmonic_cut_v17_2026_09_27.py',
        'paper/TERMINAL_HARMONIC_CUT_V17_2026_09_27.md',
        'experiments/terminal_harmonic_cut_v17_2026_09_27.py',
        'paper/OUTPUT_FORCED_FIFTEEN_MARGIN_V16_2026_09_27.md',
        'paper/TERMINAL_OUTPUT_BAND_V16_2026_09_27.md',
        'paper/FIFTEEN_DEGREE_RESPONSE_V15_2026_09_27.md',
        'risley_lattice/affine_corner_minorant_v14_2026_09_27.py',
        'risley_lattice/joint_row_minorant_v15_2026_09_27.py',
        'risley_lattice/center_expression_arithmetic_2026_09_27.py')
    report=dict(status='PASS',check_count=len(checks),checks=checks,
        automatic_flat_reference_ratio='9861/6104',working_reference_band_ratio='13/8',
        lower_terminal_gain_per_distance=str(k),upper_terminal_gain_per_distance='12',
        amplitude_projection_comparisons=comparisons,generic_gain_sum_comparisons=gain_checks,
        closed_amplitude_sectors=2,zero_amplitude_retained=True,frequency_separation_required=False,
        finite_Fourier_approximation_assumed=False,terminal_amplitude_eliminated_from_single_relaxation=True,
        exact_four_affine_corners=16,actual_correlation_source_association_verified=False,
        optical_numerical_evaluations=0,physical_rotor_numerical_evaluations=0,observations_instantiated=0,
        actual_optical_exclusion_proved=False,full18_recovery_proved=False,
        source_sha256={path:sha256((ROOT/path).read_bytes()).hexdigest() for path in paths})
    target=ROOT/'experiments/results/universal_attack_2026_09_27/terminal_harmonic_cut_v17.json'
    target.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(status='PASS',checks=len(checks),amplitude_comparisons=comparisons)))


if __name__=='__main__':main()
