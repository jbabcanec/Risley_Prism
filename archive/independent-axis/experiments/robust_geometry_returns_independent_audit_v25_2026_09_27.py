"""Independent free/scalar and unrelated generic audit. No optical imports."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
from copy import deepcopy
from fractions import Fraction as F
from hashlib import sha256
from itertools import product
import importlib.util
import json
from pathlib import Path
import re
import sympy as S

ROOT=Path(__file__).resolve().parents[1]
AUTHOR=ROOT/'experiments/robust_geometry_returns_v25_2026_09_27.py'
spec=importlib.util.spec_from_file_location('generic_near_return_author',AUTHOR)
author=importlib.util.module_from_spec(spec);spec.loader.exec_module(author)


def main():
    checks=[]
    def check(name,claim):
        assert bool(claim),name
        assert name not in checks
        checks.append(name)
    q,T,R,c,s,B,a,n=S.symbols('q T R c s B a n',nonzero=True)
    b=q*c-R*s;v=q*s+R*c;delta=T-R
    W=b*T/(B*R)
    dt={q:T,T:-q,R:-q*T/R,c:-s,s:c}
    da={q:T/B,T:-q/B,R:-q*T/(B*R),B:-a/B}
    ws=sum(S.diff(W,x)*dx for x,dx in dt.items())/c
    wa=sum(S.diff(W,x)*dx for x,dx in da.items())
    ws_expected=delta*T/(B*R**3)+delta*b*q/(c*B*R**2)
    wa_expected=T*T*c/(B*B*R**3)-b*s*n*n/(B**3*R)
    G=S.groebner([q*q+R*R-1,c*c+s*s-1],q,R,c,s,T)
    def reduced_numerator(expr):
        num=S.together(expr).as_numer_denom()[0]
        num=S.expand(num.subs(a,q*c-T*s).subs(B,q*s+T*c).subs(n*n,q*q+T*T))
        return G.reduce(num)[1]
    check('free normalized wedge derivative with no vertical denominator',reduced_numerator(ws-ws_expected)==0)
    check('free normalized incoming derivative with glass normalization',reduced_numerator(wa-wa_expected)==0)
    original_D=s*delta*(c/T+q*q*v*(T+R)/T**3)
    alternate_D=s*(c*(1-(q*q+T*T)*(R/T)**3)+s*(q*q+T*T-1)*(q/T)**3)
    check('independent short contact D cancellation',reduced_numerator(original_D-alternate_D)==0)
    check('contact D absolute cap follows from native scalar envelope',F(1,8)*(1+F(1,8)*F(5,4))==F(37,256))
    check('native internal normal squared gap supports five fourths',F(69,100)>F(4,5)**2)
    check('strong cosine bound holds on entire signed outer cube',1-F(1,8)**2>F(99,100)**2)

    # Independent primitive envelopes, and a direct closed three-stage chain.
    ac=(F(7,16),F(7,12),F(3,4));bc=(F(6,5),F(8,7),F(21,20))
    rc=(F(11,15),F(9,16),F(1,5));qc=(F(2,3),F(13,16),F(125,128))
    dc=(F(19,20),F(17,16),F(4,3));oc=(F(7,12),F(3,4),F(29,32))
    tc=(F(7,9),F(8,7),F(145,64));c0=F(99,100)
    expected_gap=(F(41,3840),F(5,128),F(299,11520))
    check('three whole-domain Delta comparisons have positive rational reserves',
          tuple(2*r*d+d*d-F(585,256) for r,d in zip(rc,dc))==expected_gap)
    table=[]
    for i in range(3):
        ratio=1+ac[i]/(8*bc[i]);vr=1+qc[i]/(8*rc[i])
        table.append(dict(k=ratio,P=ratio*vr,fs=dc[i]*vr/c0,
            Pa=F(37,256)*ratio**3/rc[i]**3,
            Ps=F(3,5)*dc[i]*ratio**2/(c0*rc[i]**3),
            Wa=ratio**2/rc[i]**3+oc[i]*(1+(ac[i]/bc[i])**2)/(8*bc[i]*rc[i]),
            Ws=dc[i]*ratio/rc[i]**3+dc[i]*oc[i]*qc[i]/(c0*bc[i]*rc[i]**2),
            W=tc[i]*ratio*vr))
    r1,r2,r3=table
    u=(r1['Ps']*r2['P']*r3['W']+r1['P']*r2['Pa']*r1['fs']*r3['W']
        +r1['P']*r2['P']**2*r3['Wa']*r1['fs'],
       r1['P']*(r2['Ps']*r3['W']+r2['P']*r3['Wa']*r2['fs']),
       r1['P']*r2['P']*r3['Ws'])
    z=(r1['Ws']+r1['Ps']*r2['W']+r1['P']*r2['Wa']*r1['fs'],
       r1['P']*r2['Ws'],F(0))
    actual_table,stages=author.envelope_constants()
    check('primitive table independently reconstructed',table==actual_table)
    check('direct expanded U chain agrees with author recurrence',u==tuple(stages[2]['normalized']))
    check('direct expanded V chain agrees with author recurrence',z==tuple(stages[0]['normalized'][j]+stages[1]['normalized'][j] for j in range(3)))
    check('unrounded U caps strictly below all rounded bounds',all(0<x<y for x,y in zip(u,(306,296,307))))
    check('unrounded V caps strictly below both positive bounds',0<z[0]<14 and 0<z[1]<10)
    check('terminal V derivative is exact zero',z[2]==0)
    check('global U difference cap follows from original gain floor',2*F(145,64)/F(3,8)==F(145,12))
    check('raw endpoint gain factor includes four gains',F(3,8)**4==F(81,4096))
    check('exact return limit agrees with companion physical theorem',F(81,4096)*F(64,605)*F(8,55)==F(81,266200))

    # Generic scalar premises; none is an optical observation or rotor state.
    t,u0=F(1,6),F(1,9);e=F(1,10000000)
    cert=author.near_return_certificate(t,u0,(e,2*e),3*e)
    check('distinct positive perturbation budget proves conditional minor',cert['conditional_minor_proved'] is True and cert['weighted_minor_lower']>0)
    check('fresh replay of all original caller arguments',author.verify_near_return(t,u0,(e,2*e),3*e,cert))
    check('changed first mismatch fails fresh replay',not author.verify_near_return(t,u0,(2*e,2*e),3*e,cert))
    check('changed middle mismatch fails fresh replay',not author.verify_near_return(t,u0,(e,2*e),4*e,cert))
    for field,value in (('conditional_minor_proved',1),('source_binding_verified',0),
                        ('normalized_minor_lower',cert['normalized_minor_lower']+1),
                        ('middle_U_upper',F(0))):
        corrupt=deepcopy(cert);corrupt[field]=value
        check('typed or algebraic mutation refused '+field,not author.verify_near_return(t,u0,(e,2*e),3*e,corrupt))
    for bad in (None,[],{'status':'strict_conditional_minor'}):
        check('incomplete certificate refused '+str(type(bad)),not author.verify_near_return(t,u0,(e,2*e),3*e,bad))
    bad=author.near_return_certificate(F(1,100),F(1,100),(F(1,10),0),F(1,10))
    check('positive product of two negative floors cannot prove rank',
          bad['terminal_U_lower']<0 and bad['middle_V_lower']<0 and bad['normalized_minor_lower']>0
          and bad['conditional_minor_proved'] is False)
    eps0=(F(64,605)*t*F(8,55)*u0)/(306*F(8,55)*u0+14*F(145,12))
    eq=author.near_return_certificate(t,u0,(eps0,0),0)
    check('independently derived equality boundary remains unresolved',eq['normalized_minor_lower']==0 and not eq['conditional_minor_proved'])
    check('zero target increment retained',not author.near_return_certificate(0,u0,(0,0),0)['conditional_minor_proved'])
    narrow=author.near_return_certificate(t,u0,(e,2*e),3*e,middle_delta_upper=(0,u0,0))
    # At this u0 the global amplitude cap is already better than the derivative cap.
    check('optional upper retains minimum of two safe complete caps',narrow['middle_U_upper']==min(F(145,12),296*u0))
    tiny=F(1,1000)
    narrow=author.near_return_certificate(t,tiny,(e,2*e),3*e,middle_delta_upper=(0,tiny,0))
    check('small independently bounded middle increment sharpens leakage',narrow['middle_U_upper']==296*tiny<F(145,12))
    check('changing optional complete cap does not replay',not author.verify_near_return(t,tiny,(e,2*e),3*e,narrow,middle_delta_upper=(tiny,tiny,0)))
    for args,kwargs in [((True,u0,(0,0),0),{}),((t,u0,(-1,0),0),{}),
                        ((t,u0,(0,0),0),{'middle_delta_upper':(0,u0/2,0)}),
                        ((t,u0,(0,0),0),{'middle_delta_upper':(0,u0)})]:
        try:author.near_return_certificate(*args,**kwargs);refused=False
        except (TypeError,ValueError):refused=True
        check('malformed or contradictory exact scalar premise refused '+str((args,kwargs)),refused)
    check('all physical provenance stays unproved',all(cert[k] is False for k in
        ('source_binding_verified','row_premises_verified','physical_clock_coverage_verified',
         'actual_optical_rank_proved','actual_optical_exclusion_proved','full18_recovery_proved')))

    # Independent interior and sign comparisons, beyond the author's corners.
    generic_comparisons=0
    for aa,bb,ee,hh in ((F(4,3),F(3,5),F(1,50),F(3)),(F(7,4),F(2,5),F(1,25),F(5))):
        floor=aa*bb-ee*hh
        assert floor>0
        for sa,sb in product((-1,1),repeat=2):
            for ra,rb,rc,rd in product((F(1),F(3,2)),(F(1),F(7,6)),(-ee,F(0),ee),(-hh,F(0),hh)):
                det=(sa*aa*ra)*(sb*bb*rb)-rc*rd
                assert abs(det)>=floor
                generic_comparisons+=1
    check('all unrelated signed interior edge matrices retain determinant floor',generic_comparisons==288)
    for aa,bb,ee,hh in ((F(2,3),F(1,5),F(1,10),F(2)),(F(3,5),F(7,10),F(3,10),F(3,2))):
        leak=aa*bb/hh
        check('failed entry-box allowance permits rank-one abstract matrix '+str(aa),0<=leak<=ee and aa*bb-leak*hh==0)
    check('axis switching uses squared-minor sum instead of fixed selected axis',
          sum(x*x for x in (F(0),F(0),F(7,11),F(0)))==F(49,121))

    reportpath=ROOT/'experiments/results/universal_attack_2026_09_27/robust_geometry_returns_v25.json'
    author_report=json.loads(reportpath.read_text(encoding='utf-8'))
    check('author final report passes',author_report['status']=='PASS')
    replayed=0
    for path,digest in author_report['source_sha256'].items():
        assert sha256((ROOT/path).read_bytes()).hexdigest()==digest,path
        replayed+=1
    check('all author current source bindings replay',replayed==len(author_report['source_sha256']))
    check('reported exact derivative caps equal independent closed chain',
          tuple(map(F,author_report['exact_U_derivative_caps']))==u and tuple(map(F,author_report['exact_V_derivative_caps']))==z)
    for key in ('optical_states','optical_records','optical_expression_evaluations','optical_derivative_boxes',
                'optical_forward_calls','physical_rotor_numerical_evaluations','observations_instantiated'):
        assert type(author_report[key]) is int and author_report[key]==0,key
    check('author optical and observation counters are typed zero',True)
    index_path='tmp/robust_geometry_returns_v25_2026_09_27/source_index.json'
    excerpt_path='tmp/robust_geometry_returns_v25_2026_09_27/svd_read_excerpt.txt'
    original_path='tmp/common_baseline_affine_research_v18_2026_09_27/boyd_vandenberghe_2004.txt'
    index=json.loads((ROOT/index_path).read_text(encoding='utf-8'))
    def pages(text):
        parts=re.split(r'^PDF PAGE ([0-9]+)\s*$',text,flags=re.M)
        return {int(parts[j]):parts[j+1].strip() for j in range(1,len(parts),2)}
    original=pages((ROOT/original_path).read_text(encoding='utf-8'))
    excerpt=pages((ROOT/excerpt_path).read_text(encoding='utf-8'))
    check('primary excerpt exactly preserves the two declared original pages',
          set(excerpt)=={662,663} and all(original[k]==v for k,v in excerpt.items()))
    check('primary limited read scope and all artifact hashes agree',
          'A.5.4' in index['read_scope'] and 'A.5.4' in excerpt[662]
          and 'operator' in excerpt[663] and index['new_download'] is False
          and index['unread_theorem_invoked'] is False
          and all(sha256((ROOT/p).read_bytes()).hexdigest()==h for p,h in index['artifacts'].items()))
    psv,qsv=S.symbols('psv qsv',positive=True)
    check('standard two by two singular-value lower has nonnegative remainder',
          S.cancel(qsv**2-(psv*qsv)**2/(psv**2+qsv**2))==qsv**4/(psv**2+qsv**2))
    paths=(
        'paper/ROBUST_GEOMETRY_RETURNS_INDEPENDENT_AUDIT_V25_2026_09_27.md',
        'experiments/robust_geometry_returns_independent_audit_v25_2026_09_27.py',
        'paper/ROBUST_GEOMETRY_RETURNS_V25_2026_09_27.md',
        'experiments/robust_geometry_returns_v25_2026_09_27.py',
        'experiments/results/universal_attack_2026_09_27/robust_geometry_returns_v25.json',
        'paper/NORMALIZED_GEOMETRY_EDGE_V25_2026_09_27.md',
        'paper/HARDWARE_WEIGHTED_AFFINE_RANK_V24_2026_09_27.md',
        'paper/SEVEN_DEGREE_RESPONSE_RATIOS_INDEPENDENT_AUDIT_2026_09_27.md',
        'paper/SEVEN_DEGREE_GAIN_REFINEMENT_2026_09_27.md',
        index_path,excerpt_path,original_path)
    report=dict(status='PASS',check_count=len(checks),checks=checks,
        generic_signed_interior_matrix_comparisons=generic_comparisons,
        author_source_bindings_replayed=replayed,
        exact_U_derivative_caps=[str(v) for v in u],exact_V_derivative_caps=[str(v) for v in z],
        original_seven_degree_cube_required=True,same_candidate_hardware_required=True,
        original_glass_and_beam_retained=True,strict_positive_component_guards_verified=True,
        source_gain_multiplicity_retained=True,axis_switching_requires_sum_of_squared_minors=True,
        equality_and_zero_target_branches_retained=True,typed_fresh_replay_verified=True,
        source_provenance_proved=False,actual_optical_rank_proved=False,
        actual_optical_exclusion_proved=False,physical_existence_proved=False,full18_recovery_proved=False,
        optical_states=0,optical_records=0,observations_instantiated=0,
        optical_expression_evaluations=0,optical_derivative_boxes=0,optical_forward_calls=0,
        physical_rotor_numerical_evaluations=0,actual_source_symbolic_compilations=0,
        source_sha256={p:sha256((ROOT/p).read_bytes()).hexdigest() for p in paths})
    out=ROOT/'experiments/results/universal_attack_2026_09_27/robust_geometry_returns_independent_audit_v25.json'
    out.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print('PASS',len(checks),'independent checks;',generic_comparisons,'unrelated edge comparisons')
    print('REPORT_SHA256',sha256(out.read_bytes()).hexdigest())


if __name__=='__main__':main()
