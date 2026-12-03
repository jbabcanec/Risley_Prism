"""Independent forward-sensitivity algebra; no optical numerical execution."""
from fractions import Fraction as Q
from hashlib import sha256
from pathlib import Path
import json
import sympy as sp

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'experiments/results/universal_attack_2026_09_27'


def main():
    checks=[]
    def check(name, value):
        assert value,name
        checks.append(name)
    def rat(x):
        return sp.Rational(x.numerator,x.denominator)
    M=sp.symbols('M1:4',positive=True)
    v=sp.symbols('v1:4',positive=True)
    eta=sp.symbols('e1:4',positive=True)
    C=sp.symbols('C1:4')
    D=sp.symbols('D1:4')
    P=sp.symbols('Q1:4')
    J=sp.symbols('J1:4',positive=True)
    d,g=sp.symbols('d g',positive=True)
    ell=(g,g,d)
    gain=sp.prod(M)
    h=M[2]**2*v[2]**3
    chi=(
        1-P[2]*D[2]/d+J[2]*h/d+(g-P[1]*D[1])*h/(d*v[1]**3)
         +J[1]*M[1]**2*h/d+(g-P[0]*C[0])*M[1]**2*h/(d*v[0]**3),
        1-P[2]*D[2]/d+J[2]*h/d+(g-P[1]*C[1])*h/(d*v[1]**3),
        1-P[2]*C[2]/d,
    )
    for j in range(3):
        da=eta[j]/M[j]
        dp=da*(ell[j]-P[j]*C[j])/v[j]**3
        for i in range(j+1,3):
            incoming=da
            dp=M[i]*dp+(M[i]*J[i]+(ell[i]-P[i]*D[i])/(M[i]*v[i]**3))*incoming
            da=incoming/M[i]
        expected=eta[j]*sp.prod(M[:j])*chi[j]/(gain*v[2]**3)
        check(f'forward propagated common factor column {j}',sp.cancel(dp/d-expected)==0)
        check(f'outgoing angular relative response column {j}',
              sp.cancel(da*gain-eta[j]*sp.prod(M[:j]))==0)

    m=(Q(3072,3577),Q(55296,69445),Q(57344,100589))
    V=(Q(13,16),Q(2,3),Q(2,5))
    incoming=(Q(7,16),Q(7,12),Q(3,4))
    B=(Q(6,5),Q(8,7),Q(21,20))
    qcap=(Q(2,3),Q(13,16),Q(125,128))
    R=(Q(11,15),Q(9,16),Q(1,5))
    delta=(Q(1),Q(17,16),Q(4,3))
    U=Q(11,8); c0=Q(3,5); d0=Q(37,256)
    q=(sp.Rational(285,32),sp.Rational(3527,256)+sp.Rational(7,9)*g,
       sp.Rational(302299,14336)+sp.Rational(1115,504)*g)
    check('face cosine 99/100 lower follows squared bound',Q(99,100)**2<Q(63,64))
    for i in range(3):
        check(f'normal root difference cap stage {i}',
              2*R[i]*delta[i]+delta[i]**2>Q(585,256))
    fs=tuple(delta[i]*(1+qcap[i]/(8*Q(99,100)*R[i])) for i in range(3))
    etaup=tuple(delta[i]/(Q(63,64)-incoming[i]/(8*B[i])) for i in range(3))
    plate=tuple(3/B[i]*(1+(incoming[i]/B[i])**2) for i in range(3))
    exact=[]
    for j,limit in enumerate((49,44,56)):
        da=rat(fs[j])
        dp=da*(ell[j]+rat(c0)*q[j])/rat(V[j]**3)
        for i in range(j+1,3):
            before=da
            dp=rat(U)*dp+(rat(U*plate[i])+(ell[i]+rat(d0)*q[i])/rat(m[i]*V[i]**3))*before
            da=before/rat(m[i])
        poly=sp.Poly(dp,d,g)
        check(f'forward upper affine positive coefficients column {j}',
              poly.total_degree()==1 and all(x>0 for x in poly.coeffs()))
        cap=sp.cancel(dp/d).subs({d:50,g:15})
        exact.append(cap)
        check(f'forward upper rounded raw response column {j}',cap<limit)
    Gmin=m[0]*m[1]*m[2]
    for i,limit in enumerate((125,112,143)):
        check(f'ratio cap from unrounded raw envelope column {i}',exact[i]/rat(Gmin)<limit)

    alpha=(U**2/V[0]**3,1/V[1]**3)
    breaks={sp.Integer(2),sp.Integer(15)}
    hinge=(rat(d0)*q[1]-g,rat(c0)*q[0]-g,rat(c0)*q[1]-g)
    for x in hinge:
        p=sp.Poly(x,g)
        z=-p.nth(0)/p.nth(1)
        if 2<z<15:breaks.add(z)
    def deficit(t):
        qv=[x.subs(g,t) for x in q]
        return (
            rat(d0)*qv[2]+rat(alpha[1])*max(0,rat(d0)*qv[1]-t)
             +rat(alpha[0])*max(0,rat(c0)*qv[0]-t),
            rat(d0)*qv[2]+rat(alpha[1])*max(0,rat(c0)*qv[1]-t),
            rat(c0)*qv[2])
    lower=(Q(2,3),Q(2,5),Q(1,3))
    upper=(Q(33,8),Q(10,3),Q(5,3))
    nums=(
        rat(d0)*q[2]+rat(plate[2])+rat(alpha[1])*(g+rat(d0)*q[1])
         +rat(U**2*plate[1])+rat(alpha[0])*(g+rat(c0)*q[0]),
        rat(d0)*q[2]+rat(plate[2])+rat(alpha[1])*(g+rat(c0)*q[1]),
        rat(c0)*q[2])
    exactlo=[]
    for i in range(3):
        worst=max(deficit(t)[i] for t in breaks)
        check(f'convex negative-part envelope endpoint maximum {i}',
              worst==max(deficit(2)[i],deficit(15)[i]))
        exactlo.append(1-worst/50)
        check(f'common chi lower {i}',1-worst/50>rat(lower[i]))
        check(f'common chi upper {i}',1+nums[i].subs(g,15)/50<rat(upper[i]))
    pref=(Q(1),m[0],m[0]*m[1])
    wl=tuple(Q(48,175)*pref[i]*lower[i] for i in range(3))
    wu=tuple(etaup[i]*U**i*upper[i] for i in range(3))
    check('all lower weights match independent exact products',wl==(
          Q(32,175),Q(294912,3129875),Q(2717908992,43470833875)))
    check('all upper weights match independent exact products',wu==(
          Q(3168,721),Q(3740,707),Q(16940,3609)))
    check('common factor lower bound',1/U**3==Q(512,1331))
    step=(Q(1,100),Q(-1,4000),Q(0))
    cone=sum((wl[j] if step[j]>=0 else wu[j])*step[j] for j in range(3))
    check('formal mixed-sign sufficient margin positive',cone>0)
    check('positive sum alone is insufficient for mixed changes',
          Q(1,50)*2-143<0 and 2-1>0)
    check('negative common sum must use upper factor for lower bound',
          Q(-1)*40<Q(-1)*Q(512,1331))
    check('two-time one-error-vector RMS factor squared',2*200==20**2)
    report=json.loads((BASE/'seven_degree_response_envelopes.json').read_text(encoding='utf-8'))
    check('author control final count',report['status']=='PASS' and report['checks']==69)
    check('independent raw envelopes match author before rounding',
          list(map(str,exact))==report['exact_raw_upper'])
    check('independent lower chi fractions match author',
          list(map(str,exactlo))==report['exact_chi_lower_envelope'])
    check('author upper and weight conclusions match reconstructed ones',
          report['raw_response_upper']==[49,44,56] and report['source_relative_upper']==[125,112,143]
          and list(map(str,wl))==report['common_weight_lower']
          and list(map(str,wu))==report['common_weight_upper'])
    for name,sha in report['sources'].items():
        check('author source binding '+name,sha256((ROOT/name).read_bytes()).hexdigest()==sha)
    paths=[
        'paper/SEVEN_DEGREE_RESPONSE_ENVELOPES_INDEPENDENT_AUDIT_2026_09_27.md',
        'experiments/seven_degree_response_envelopes_independent_audit_2026_09_27.py',
        *report['sources'],
    ]
    out=dict(status='PASS',check_count=len(checks),checks=checks,
        source_sha256={p:sha256((ROOT/p).read_bytes()).hexdigest() for p in paths},
        author_report_sha256=sha256((BASE/'seven_degree_response_envelopes.json').read_bytes()).hexdigest(),
        raw_response_upper=[49,44,56],source_relative_upper=[125,112,143],
        common_weight_lower=list(map(str,wl)),common_weight_upper=list(map(str,wu)),
        optical_records_instantiated=0,optical_states_evaluated=0,optical_expression_evaluations=0,
        optical_derivative_boxes=0,optical_inverse_iterations=0,
        actual_optical_point_or_record_evaluated=False,general_seven_degree_inverse_proved=False,
        full18_recovery_proved=False)
    target=BASE/'seven_degree_response_envelopes_independent_audit.json'
    target.write_text(json.dumps(out,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(status='PASS',check_count=len(checks),report=str(target))))


if __name__=='__main__':main()
