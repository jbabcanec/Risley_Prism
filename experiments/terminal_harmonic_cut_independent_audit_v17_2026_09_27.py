"""Independent free-algebra and unrelated generic-DAG audit; no optical calls."""
from copy import deepcopy
from fractions import Fraction as F
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import sys
import sympy as S

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from risley_lattice import terminal_harmonic_cut_v17_2026_09_27 as cut
from risley_lattice import center_expression_arithmetic_2026_09_27 as arithmetic


def main():
    checks=[]
    def check(name,value):
        assert bool(value),name
        checks.append(name)
    # Free variables and identities, not an optical state or substitution.
    q,r,t,c,s=S.symbols('q r t c s',real=True)
    B=q*s+t*c;v=q*s+r*c
    check('inverse-gain numerator identity',S.expand(v*t-B*r-q*s*(t-r))==0)
    h,u,w=S.symbols('h u w',real=True)
    check('tangent chain identity on the unit circle',S.expand(w*(w*h)-u*(-u*h)-h-h*(u*u+w*w-1))==0)
    glass=F(13,10)**2-F(1,2)
    check('closed glass endpoint retains strict glass-root floor',glass>F(109,100)**2)
    dev=F(13,50)*F(3,2)/F(109,100)
    change=F(13,50)*F(3,2)/(F(24,25)*F(7,10)*F(1,2))
    flat=(1+dev)/14+change+dev
    check('flat-reference bound independently reconstructed',flat==F(9861,6104))
    check('two nested strict reference bands',flat<F(13,8)<F(1019,597))
    lower=(F(3057)-F(1791)*F(13,8))/11000
    upper=F(3,2)/(F(24,25)*F(1,2)*F(7,10))*(1+F(2,5)+F(13,50)*F(11,32)+F(13,8)*(F(13,50)*(1+F(2,5))+F(11,32)))
    check('terminal lower coefficient reconstructed',lower==F(1173,88000)==cut.LOWER_GAIN)
    check('terminal upper coefficient reconstructed',upper==F(84463,7168)<cut.UPPER_GAIN)
    ex,ey,nx,ny=S.symbols('ex ey nx ny',real=True)
    check('two-axis noise support inequality is a square',S.expand((ex*ex+ey*ey)*(nx*nx+ny*ny)-(ex*nx+ey*ny)**2-(ex*ny-ey*nx)**2)==0)
    check('selected rows cannot replace original RMS sample count',200*3*(F(1,100)**2+F(1,50)**2)>3*3*(F(1,100)**2+F(1,50)**2))
    # Dimensionless scalar inequalities with freely chosen constants.
    projections=0
    for lo,hi in ((F(0),F(0)),(F(0),F(2,3)),(F(1,7),F(1,7)),(F(1,4),F(3,4))):
        for lowgain,highgain,noise in ((F(2,7),F(9,4),F(0)),(F(1,6),F(13,5),F(2,9))):
            for p in tuple(F(j,11) for j in range(-8,27))+(lowgain*lo-noise,highgain*hi+noise):
                projected=lowgain*lo-noise<=p<=highgain*hi+noise
                witness_lo=max(lo,(p-noise)/highgain)
                witness_hi=min(hi,(p+noise)/lowgain)
                assert projected==(witness_lo<=witness_hi)
                if projected:
                    witness=(witness_lo+witness_hi)/2
                    assert lo<=witness<=hi and lowgain*witness-noise<=p<=highgain*witness+noise
                projections+=1
    check('296 independent scalar projection and witness checks',projections==296)

    builder=arithmetic.ExpressionBuilder()
    x=builder.input('x');d=builder.input('d');g=builder.input('g');p=builder.input('p');z=builder.input('z')
    P=25*d+g*(1+x.square())+p-z
    dag=builder.freeze({'C':P})
    box={'x':(0,F(1,2)),'d':(2,3),'g':(-1,1),'p':(-1,1),'z':(-1,1)}
    args=dict(correlation_output='C',affine_names=('g','p','z','d'),distance_name='d',
        amplitude_interval=(0,F(1,2)),sector=1,selected_samples=(1,8),original_sample_count=10,
        axis_rms=(F(1,10),F(1,5)))
    cert=cut.certify_terminal_harmonic(dag,box,**args)
    check('distinct upper-gap fixture excludes',cert['status']=='ready' and cert['relaxation_excluded'] and cert['gap_lower_bounds'][cut.UPPER_GAP]>0)
    check('shared distance and all-corner lower exact',cert['gap_lower_bounds'][cut.UPPER_GAP]==F(91,4))
    check('axis RMS combines before square-root',cert['context']['noise_squared']==1)
    check('fresh replay accepts exact full certificate',cut.verify_terminal_harmonic(dag,box,cert,**args))
    check('all accepted variants contain sixteen corners',all(len(vv['corner_lower_bounds'])==16 for vv in cert['variant_certificates'] if vv['status']=='ready'))
    feasible=builder.freeze({'C':4*d})
    feasible_cert=cut.certify_terminal_harmonic(feasible,box,**{**args,'amplitude_interval':(F(1,5),F(1,2)),'axis_rms':(0,0)})
    check('whole generic feasible family remains',not feasible_cert['relaxation_excluded'])
    opposite=cut.certify_terminal_harmonic(feasible,box,**{**args,'sector':-1,'axis_rms':(0,0)})
    check('negative sector is applied once',opposite['relaxation_excluded'] and opposite['gap_lower_bounds'][cut.LOWER_GAP]==8)
    adverse=builder.freeze({'C':12*d+2+g+p+z})
    adverse_cert=cut.certify_terminal_harmonic(adverse,box,**{**args,'axis_rms':(0,0)})
    check('one adverse corner prevents exclusion',adverse_cert['gap_lower_bounds'][cut.UPPER_GAP]==-1 and not adverse_cert['relaxation_excluded'])
    for cap in (0,1,2):
        limited=cut.certify_terminal_harmonic(dag,box,**args,max_corner_variants=cap)
        check('incomplete upper variants never exclude cap '+str(cap),not limited['relaxation_excluded'])
    three=cut.certify_terminal_harmonic(dag,box,**args,max_corner_variants=3)
    check('one complete upper variant suffices',three['relaxation_excluded'])
    constant=builder.freeze({'C':builder.constant(-1)})
    boundary_args={**args,'selected_samples':(1,),'original_sample_count':4,'axis_rms':(F(1,2),0)}
    boundary=cut.certify_terminal_harmonic(constant,box,**boundary_args)
    check('positive lower equality with noise retained',boundary['gap_lower_bounds'][cut.LOWER_GAP]==1 and boundary['context']['noise_squared']==1 and not boundary['relaxation_excluded'])
    smaller=cut.certify_terminal_harmonic(constant,box,**{**boundary_args,'axis_rms':(F(49,100),0)})
    check('strict threshold excludes below equality',smaller['relaxation_excluded'])
    zero=cut.certify_terminal_harmonic(constant,box,**{**boundary_args,'amplitude_interval':(0,0),'axis_rms':(1,0)})
    check('zero amplitude with compatible noise retained',not zero['relaxation_excluded'])
    check('negative lower bound cannot exclude by squaring',all(v<0 for v in feasible_cert['gap_lower_bounds'].values()) and not feasible_cert['relaxation_excluded'])
    mutations=[('same-cardinality selected subset',{'selected_samples':(2,8)}),('N',{'original_sample_count':11}),('sector',{'sector':-1}),('allowance',{'axis_rms':(F(1,11),F(1,5))}),('amplitude',{'amplitude_interval':(0,F(2,3))}),('affine order',{'affine_names':('d','g','p','z')})]
    for label,over in mutations:
        check('caller context rebound '+label,not cut.verify_terminal_harmonic(dag,box,cert,**{**args,**over}))
    check('source expression rebound',not cut.verify_terminal_harmonic(feasible,box,cert,**args))
    check('whole input interval rebound',not cut.verify_terminal_harmonic(dag,{**box,'d':(1,3)},cert,**args))
    changed=deepcopy(cert);changed['variant_certificates'][0]['corner_lower_bounds']=changed['variant_certificates'][0]['corner_lower_bounds'][:-1]
    check('missing saved corner rejected',not cut.verify_terminal_harmonic(dag,box,changed,**args))
    changed=deepcopy(cert);changed['context']['sector']=True
    check('equal bool integer alias rejected by typed digest',changed==cert and not cut.verify_terminal_harmonic(dag,box,changed,**args))
    changed=deepcopy(cert);changed['actual_optical_exclusion_proved']=True
    check('forged optical scope rejected',not cut.verify_terminal_harmonic(dag,box,changed,**args))
    for bad in (None,[],{},'certificate'):
        check('malformed certificate refused '+repr(bad),not cut.verify_terminal_harmonic(dag,box,bad,**args))
    bad_affine=builder.freeze({'C':d*g})
    nonlinear=cut.certify_terminal_harmonic(bad_affine,box,**args)
    check('false joint affinity unresolved',nonlinear['status']=='unresolved' and not nonlinear['relaxation_excluded'])
    domain_builder=arithmetic.ExpressionBuilder()
    inputs={name:domain_builder.input(name) for name in box}
    hidden=(inputs['x']-1).sqrt()
    domain=domain_builder.freeze({'C':domain_builder.constant(-1),'unused':hidden})
    failed=cut.certify_terminal_harmonic(domain,box,**args)
    check('unused original radical domain cannot be erased',failed['status']=='unresolved' and not failed['relaxation_excluded'])
    for label,over in (('boolean sector',{'sector':True}),('boolean sample',{'selected_samples':(True,8)}),('duplicate sample',{'selected_samples':(1,1)}),('negative noise',{'axis_rms':(-1,0)}),('float noise',{'axis_rms':(.01,0)}),('negative amplitude',{'amplitude_interval':(-1,0)})):
        refused=False
        try:cut.certify_terminal_harmonic(dag,box,**{**args,**over})
        except (ValueError,TypeError):refused=True
        check('bad input refused '+label,refused)
    check('source and existence scopes remain unproved',all(cert[name] is False for name in ('source_binding_verified','optical_association_verified','data_margin_hypotheses_verified','actual_optical_exclusion_proved','physical_existence_proved','full18_recovery_proved')))

    paths=('paper/TERMINAL_HARMONIC_CUT_V17_2026_09_27.md','risley_lattice/terminal_harmonic_cut_v17_2026_09_27.py',
        'experiments/terminal_harmonic_cut_v17_2026_09_27.py','experiments/results/universal_attack_2026_09_27/terminal_harmonic_cut_v17.json',
        'paper/TERMINAL_HARMONIC_CUT_INDEPENDENT_AUDIT_V17_2026_09_27.md','experiments/terminal_harmonic_cut_independent_audit_v17_2026_09_27.py',
        'paper/TERMINAL_OUTPUT_BAND_V16_2026_09_27.md','paper/OUTPUT_FORCED_FIFTEEN_MARGIN_V16_2026_09_27.md',
        'paper/FIFTEEN_DEGREE_RESPONSE_V15_2026_09_27.md','risley_lattice/affine_corner_minorant_v14_2026_09_27.py',
        'risley_lattice/joint_row_minorant_v15_2026_09_27.py','risley_lattice/center_expression_arithmetic_2026_09_27.py')
    report=dict(status='PASS',check_count=len(checks),checks=checks,scalar_projection_checks=projections,
        automatic_flat_reference_ratio=str(flat),lower_gain_per_distance=str(lower),upper_gain_envelope=str(upper),
        actual_optical_exclusion_proved=False,full18_recovery_proved=False,
        optical_states=0,optical_records=0,optical_expression_evaluations=0,optical_derivative_boxes=0,optical_forward_calls=0,
        optical_observations_instantiated=0,physical_rotor_numerical_evaluations=0,
        source_sha256={path:sha256((ROOT/path).read_bytes()).hexdigest() for path in paths})
    target=ROOT/'experiments/results/universal_attack_2026_09_27/terminal_harmonic_independent_audit_v17.json'
    target.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(status='PASS',checks=len(checks),scalar_projection_checks=projections)))


if __name__=='__main__':main()
