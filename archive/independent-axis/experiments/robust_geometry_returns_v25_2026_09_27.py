"""Exact scalar envelopes and unrelated generic edge controls; zero optics."""
from copy import deepcopy
from fractions import Fraction as F
from hashlib import sha256
from itertools import product
import json
import re
from pathlib import Path
import sympy as S

ROOT=Path(__file__).resolve().parents[1]
LU=(F(306),F(296),F(307));LV=(F(14),F(10),F(0))
ALPHA=F(64,605);BETA=F(8,55);HMAX=F(145,12);K4=F(81,4096)


def rational(value):
    if type(value) is bool or not isinstance(value,(int,F)):raise ValueError('Exact rational scalar required')
    return F(value)


def canonical(value):
    if isinstance(value,F):return ['rational',value.numerator,value.denominator]
    if type(value) is dict:return {key:canonical(v) for key,v in value.items()}
    if type(value) in (list,tuple):return [type(value).__name__,[canonical(v) for v in value]]
    if type(value) in (bool,int,str) or value is None:return [type(value).__name__,value]
    raise ValueError('unsupported certificate value')


def near_return_certificate(terminal_target,middle_target,terminal_mismatch,middle_mismatch,*,middle_delta_upper=None):
    """Conditional scalar theorem; does not authenticate actual rows or returns."""
    t,u=rational(terminal_target),rational(middle_target)
    eps=tuple(map(rational,terminal_mismatch));em=rational(middle_mismatch)
    if len(eps)!=2 or min(t,u,*eps,em)<0:raise ValueError('Nonnegative complete return bounds required')
    hh=HMAX;md=None
    if middle_delta_upper is not None:
        md=tuple(map(rational,middle_delta_upper))
        if len(md)!=3 or min(md)<0 or md[1]<u:raise ValueError('Complete compatible middle upper bounds required')
        hh=min(hh,sum(c*d for c,d in zip(LU,md)))
    aa=ALPHA*t-LU[0]*eps[0]-LU[1]*eps[1]
    bb=BETA*u-LV[0]*em
    ee=LV[0]*eps[0]+LV[1]*eps[1]
    delta=aa*bb-ee*hh
    proved=aa>0 and bb>0 and delta>0
    return dict(schema='risley.robust_geometry_returns.v25.generic',
        status='strict_conditional_minor' if proved else 'unresolved',
        inputs=dict(terminal_target=t,middle_target=u,terminal_mismatch=eps,middle_mismatch=em,middle_delta_upper=md),
        terminal_U_lower=aa,middle_V_lower=bb,terminal_V_upper=ee,middle_U_upper=hh,
        normalized_minor_lower=delta,weighted_minor_lower=K4*delta if proved else F(0),
        conditional_minor_proved=proved,source_binding_verified=False,row_premises_verified=False,
        physical_clock_coverage_verified=False,actual_optical_rank_proved=False,
        actual_optical_exclusion_proved=False,physical_existence_proved=False,full18_recovery_proved=False)


def verify_near_return(terminal_target,middle_target,terminal_mismatch,middle_mismatch,certificate,*,middle_delta_upper=None):
    try:
        expected=near_return_certificate(terminal_target,middle_target,terminal_mismatch,middle_mismatch,middle_delta_upper=middle_delta_upper)
        return expected==certificate and canonical(expected)==canonical(certificate)
    except (ValueError,TypeError,KeyError,ArithmeticError):return False


def envelope_constants():
    c=F(99,100);delta=(F(19,20),F(17,16),F(4,3))
    aa=(F(7,16),F(7,12),F(3,4));bb=(F(6,5),F(8,7),F(21,20))
    rr=(F(11,15),F(9,16),F(1,5));qq=(F(2,3),F(13,16),F(125,128))
    out=(F(7,12),F(3,4),F(29,32));tau=(F(7,9),F(8,7),F(145,64))
    table=[]
    for i in range(3):
        k=1+aa[i]/(8*bb[i]);p=k*(1+qq[i]/(8*rr[i]))
        table.append(dict(k=k,P=p,fs=delta[i]/c*(1+qq[i]/(8*rr[i])),
            Pa=F(37,256)*k**3/rr[i]**3,
            Ps=F(3,5)*delta[i]*k*k/(c*rr[i]**3),
            Wa=k*k/rr[i]**3+out[i]/(8*bb[i]*rr[i])*(1+(aa[i]/bb[i])**2),
            Ws=delta[i]*k/rr[i]**3+delta[i]*out[i]*qq[i]/(c*bb[i]*rr[i]**2),
            W=tau[i]*p))
    angular=[F(0)]*3;reciprocal=[F(0)]*3;prefix=F(1);stages=[]
    for i,row in enumerate(table):
        normalized=[prefix*(row['Wa']*angular[j]+(row['Ws'] if i==j else 0))+row['W']*reciprocal[j] for j in range(3)]
        nextangular=[row['P']*angular[j]+(row['fs'] if i==j else 0) for j in range(3)]
        nextreciprocal=[row['P']*reciprocal[j]+prefix*(row['Pa']*angular[j]+(row['Ps'] if i==j else 0)) for j in range(3)]
        angular,reciprocal,prefix=nextangular,nextreciprocal,prefix*row['P']
        stages.append(dict(angular=angular,reciprocal=reciprocal,prefix=prefix,normalized=normalized))
    return table,stages


def main():
    checks=[]
    def check(name,value):
        assert bool(value),name
        assert name not in checks
        checks.append(name)
    # Differentiate original free quantities and eliminate only exact identities.
    b,v,q,B,T,R,a,s,c,n,delta=S.symbols('b v q B T R a s c n delta',nonzero=True)
    W=b*T/(B*R)
    Wa=(S.diff(W,b)*v*T/(B*R)+S.diff(W,T)*(-q/B)+S.diff(W,B)*(-a/B)+S.diff(W,R)*(-q*T/(B*R)))
    expected=T*T*c/(B*B*R**3)-b*s*n*n/(B**3*R)
    reduced=S.cancel((Wa-expected).subs(v,(c-b*q)/R).subs(a,(q*B-n*n*s)/T))
    check('original W incoming derivative retains both cancellations',reduced==0)
    Ws=(S.diff(W,b)*v*delta/(c*R)+S.diff(W,T)*(-q/c)+S.diff(W,R)*(-q*T/(c*R)))
    expected=delta*T/(B*R**3)+delta*b*q/(c*B*R**2)
    check('original W wedge derivative has no outgoing vertical denominator',S.cancel((Ws-expected).subs(v,(c-b*q)/R).subs(delta,T-R))==0)
    M,C,D,fs=S.symbols('M C D fs',nonzero=True)
    check('reciprocal gain incoming contact sign',S.cancel((-(-D/(M*v**3))/M**2).subs(M,B*R/(v*T))-D*T**3/(B**3*R**3))==0)
    check('reciprocal gain wedge contact sign',S.cancel((C*fs/(M*M*v**3)).subs(M,B*R/(v*T)).subs(fs,v*delta/(c*R))-C*delta*T*T/(c*B*B*R**3))==0)
    check('glass ratio square identity used by Wa cap',S.cancel((1+a*a/(B*B))-n*n/(B*B)).subs(n*n,B*B+a*a)==0)
    check('safe scalar cosine cap',F(99,100)**2<F(63,64))
    roots=(F(11,15),F(9,16),F(1,5));deltas=(F(19,20),F(17,16),F(4,3))
    gaps=tuple(2*r*d+d*d-F(585,256) for r,d in zip(roots,deltas))
    check('three strictly positive Delta envelope square gaps',gaps==(F(41,3840),F(5,128),F(299,11520)))
    table,stages=envelope_constants()
    check('prefix gain caps equal frozen seven degree reciprocal bounds',tuple(row['P'] for row in table)==(F(3577,3072),F(69445,55296),F(100589,57344)))
    ucap=stages[2]['normalized'];vcap=[stages[0]['normalized'][j]+stages[1]['normalized'][j] for j in range(3)]
    for j in range(3):check('exact rational U derivative cap '+str(j+1),0<=ucap[j]<LU[j])
    for j in range(2):check('exact rational V derivative cap '+str(j+1),0<=vcap[j]<LV[j])
    check('terminal gap feature derivative is exactly zero',vcap[2]==0)
    # Independently reconstruct derivative recurrences with formal majorants.
    x=S.symbols('x0:3');AA=S.symbols('aa0:3');WW=S.symbols('ww0:3');PP=S.symbols('pp0:3')
    fsi=S.symbols('fs0:3');pai=S.symbols('pa0:3');psi=S.symbols('ps0:3');wai=S.symbols('wa0:3');wsi=S.symbols('ws0:3')
    incoming=S.Integer(0);prefix=S.Integer(1);formal=[]
    for i in range(3):
        pi=PP[i]+pai[i]*incoming+psi[i]*x[i]
        wi=WW[i]+wai[i]*incoming+wsi[i]*x[i]
        formal.append(prefix*wi)
        incoming=AA[i]+PP[i]*incoming+fsi[i]*x[i]
        # The constant incoming offsets must be zero for this formal first jet.
        incoming=incoming.subs({z:0 for z in AA})
        prefix=prefix*pi
    subs={xj:0 for xj in x}
    values={PP[i]:table[i]['P'] for i in range(3)}
    values.update({WW[i]:table[i]['W'] for i in range(3)})
    for vars_,name in ((fsi,'fs'),(pai,'Pa'),(psi,'Ps'),(wai,'Wa'),(wsi,'Ws')):values.update({vars_[i]:table[i][name] for i in range(3)})
    for i in range(3):
        check('independent formal first jet chain '+str(i+1),all(S.diff(formal[i],x[j]).subs(subs).subs(values)==stages[i]['normalized'][j] for j in range(3)))
    check('global normalized distance difference cap retains shared gain',2*F(145,64)/F(3,8)==HMAX)
    check('four source gains give weighted edge determinant factor',F(3,8)**4==K4)
    check('zero error formula agrees with exact return constant',K4*ALPHA*BETA==F(81,266200))

    small=F(1,1000000)
    cert=near_return_certificate(F(1,7),F(1,7),(small,small),small)
    check('explicit nonzero upstream allowance preserves physical conditional minor',cert['conditional_minor_proved'])
    check('nonzero allowance leaves a positive exact weighted determinant lower',cert['weighted_minor_lower']>0)
    check('fresh exact scalar context replay',verify_near_return(F(1,7),F(1,7),(small,small),small,cert))
    check('different target does not replay',not verify_near_return(F(1,8),F(1,7),(small,small),small,cert))
    bad=deepcopy(cert);bad['source_binding_verified']=0
    check('Boolean integer proof aliases refused',not verify_near_return(F(1,7),F(1,7),(small,small),small,bad))
    bad=deepcopy(cert);bad['normalized_minor_lower']+=F(1,1000)
    check('forged determinant surplus refused',not verify_near_return(F(1,7),F(1,7),(small,small),small,bad))
    for args in ((0,F(1,7),(0,0),0),(F(1,7),0,(0,0),0),(F(1,7),F(1,7),(F(1,100),0),0)):
        check('zero target or excessive upstream mismatch retained '+str(args),not near_return_certificate(*args)['conditional_minor_proved'])
    # Exact strict-boundary construction solves the affine epsilon equation.
    target=F(1,7);em=F(0)
    eps_boundary=(ALPHA*target*BETA*target)/(LU[0]*BETA*target+LV[0]*HMAX)
    equality=near_return_certificate(target,target,(eps_boundary,0),em)
    check('exact zero determinant allowance boundary remains unresolved',equality['normalized_minor_lower']==0 and not equality['conditional_minor_proved'])
    tighter=near_return_certificate(F(1,100),F(1,100),(F(1,1000000),0),0,middle_delta_upper=(0,F(1,100),0))
    loose=near_return_certificate(F(1,100),F(1,100),(F(1,1000000),0),0)
    check('independently bounded middle difference improves the same leakage formula',tighter['middle_U_upper']<loose['middle_U_upper'] and tighter['normalized_minor_lower']>loose['normalized_minor_lower'])
    for badargs in ((True,1,(0,0),0),(1,1,(-1,0),0),(1,1,(0,),0)):
        try:near_return_certificate(*badargs);refused=False
        except ValueError:refused=True
        check('malformed exact return premise refused '+str(badargs),refused)

    # Distinct generic matrices, not optical coefficients or observations.
    rectangle_checks=0
    for aa,bb,ee,hh in ((F(3,2),F(2,3),F(1,20),F(4)),(F(2),F(1),F(1,3),F(3)),(F(1,4),F(3),F(1,100),F(7))):
        margin=aa*bb-ee*hh
        for se,sf,leak,cross in product((-1,1),repeat=4):
            determinant=se*aa*sf*bb-leak*ee*cross*hh
            assert abs(determinant)>=margin
            rectangle_checks+=1
        check('abstract independent edge box lower is attained '+str(aa),min(abs(se*aa*sf*bb-leak*ee*cross*hh) for se,sf,leak,cross in product((-1,1),repeat=4))==margin)
    check('signed edge orientation controls complete',rectangle_checks==48)
    for aa,bb,ee,hh in ((F(1),F(1),F(1),F(2)),(F(2),F(3),F(3),F(2)),(F(1,3),F(2),F(1),F(1))):
        leakage=aa*bb/hh
        check('failed abstract allowance admits exact rank one matrix '+str(aa),0<=leakage<=ee and aa*bb-leakage*hh==0)
    check('no generic gate asserts row or optical provenance',all(cert[key] is False for key in ('source_binding_verified','row_premises_verified','physical_clock_coverage_verified','actual_optical_rank_proved','actual_optical_exclusion_proved','full18_recovery_proved')))
    # SVD consequence is checked by free determinant identity; no matrix data fit.
    l1,l2=S.symbols('l1 l2',positive=True)
    check('two singular values give determinant over Frobenius lower',S.cancel(l2*l2-l1*l1*l2*l2/(l1*l1+l2*l2))==l2**4/(l1*l1+l2*l2))

    primary='tmp/common_baseline_affine_research_v18_2026_09_27/boyd_vandenberghe_2004.txt'
    contact_source='paper/SEVEN_DEGREE_RESPONSE_RATIOS_INDEPENDENT_AUDIT_2026_09_27.md'
    check('sharper incoming contact cap binds its precise frozen proof',
          '37/256' in (ROOT/contact_source).read_text(encoding='utf-8'))
    text=(ROOT/primary).read_text(encoding='utf-8')
    check('retained primary contains the inspected SVD operator norm statements','The righthand expression shows that the maximum singular value' in text and 'operator' in text and 'singular value decomposition (SVD)' in text)
    index_path='tmp/robust_geometry_returns_v25_2026_09_27/source_index.json'
    excerpt_path='tmp/robust_geometry_returns_v25_2026_09_27/svd_read_excerpt.txt'
    index=json.loads((ROOT/index_path).read_text(encoding='utf-8'))
    def pages(value):
        parts=re.split(r'^PDF PAGE ([0-9]+)\s*$',value,flags=re.M)
        return {int(parts[i]):parts[i+1].strip() for i in range(1,len(parts),2)}
    original=pages(text);excerpt=pages((ROOT/excerpt_path).read_text(encoding='utf-8'))
    check('new SVD excerpt matches exactly the original retained pages',set(excerpt)=={662,663} and all(original[k]==v for k,v in excerpt.items()) and 'A.5.4' in original[662])
    check('primary index binds artifacts and corrected limited section scope',all(sha256((ROOT/p).read_bytes()).hexdigest()==h for p,h in index['artifacts'].items()) and 'A.5.4' in index['read_scope'] and index['new_download'] is False and index['unread_theorem_invoked'] is False)
    paths=('paper/ROBUST_GEOMETRY_RETURNS_V25_2026_09_27.md','experiments/robust_geometry_returns_v25_2026_09_27.py',
           'paper/NORMALIZED_GEOMETRY_EDGE_V25_2026_09_27.md',
           'paper/SEVEN_DEGREE_RESPONSE_RATIOS_2026_09_27.md','paper/SEVEN_DEGREE_GAIN_REFINEMENT_2026_09_27.md',
           'paper/SEVEN_DEGREE_RESEARCH_2026_09_27.md','paper/HARDWARE_WEIGHTED_AFFINE_RANK_V24_2026_09_27.md',primary,index_path,excerpt_path,contact_source)
    report=dict(status='PASS',check_count=len(checks),checks=checks,
        scalar_envelope_table=[{k:str(v) for k,v in row.items()} for row in table],
        exact_U_derivative_caps=[str(v) for v in ucap],exact_V_derivative_caps=[str(v) for v in vcap],
        simple_U_derivative_caps=[str(v) for v in LU],simple_V_derivative_caps=[str(v) for v in LV],
        example_normalized_minor_lower=str(cert['normalized_minor_lower']),example_weighted_minor_lower=str(cert['weighted_minor_lower']),
        generic_signed_edge_corner_checks=rectangle_checks,
        full_native_seven_degree_effective_cube_required=True,approximate_return_minor_proved=True,
        same_candidate_hardware_across_each_edge_required=True,all18_unknowns_retained=True,
        zero_targets_failed_allowances_and_boundary_retained=True,phase_axis_choice_may_vary=True,
        actual_return_rows_or_clock_coverage_verified=False,actual_source_compiler_implemented=False,
        actual_optical_rank_proved=False,actual_optical_exclusion_proved=False,physical_existence_proved=False,full18_recovery_proved=False,
        source_binding_verified=False,
        primary_source=dict(url='https://web.stanford.edu/~boyd/cvxbook/bv_cvxbook.pdf',
            read_scope='Appendix A.5.4, printed648-649, PDF662-663: SVD, Gram eigenvalues and operator norm; retained original text, no new download',
            specialized_determinant_perturbation_proved_directly=True,unread_theorem_invoked=False),
        optical_states=0,optical_records=0,optical_expression_evaluations=0,optical_derivative_boxes=0,
        optical_forward_calls=0,physical_rotor_numerical_evaluations=0,observations_instantiated=0,
        actual_source_symbolic_compilations=0,
        source_sha256={p:sha256((ROOT/p).read_bytes()).hexdigest() for p in paths})
    path=ROOT/'experiments/results/universal_attack_2026_09_27/robust_geometry_returns_v25.json'
    path.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(status='PASS',check_count=len(checks),report_sha256=sha256(path.read_bytes()).hexdigest())))


if __name__=='__main__':main()
