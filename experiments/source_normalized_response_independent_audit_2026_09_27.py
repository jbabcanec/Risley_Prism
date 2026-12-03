"""Free identities and a distinct noncentered generic three-coordinate audit."""
from pathlib import Path
import hashlib
import json
import sympy as s

ROOT=Path(__file__).resolve().parents[1]


def main():
    checks=[]
    def check(label,test):
        assert test,label
        checks.append(label)
    Q=s.Rational
    x=s.symbols('x0:3',real=True)
    v=s.Matrix(x)
    offset=s.Matrix([Q(1,8),-Q(1,8),Q(1,16)])
    U=[offset+sign*s.eye(3)[:,j]/2 for j in range(3) for sign in (-1,1)]
    centered=[u-offset for u in U]
    mean=lambda items:sum(items)/6
    check('six-row design has nonzero exact mean',sum(U,s.zeros(3,1))/6==offset)
    H=sum((u*u.T for u in centered),s.zeros(3))/6
    check('independent centered Gram is I/12',H==s.eye(3)/12)
    h=max(mean([u[j]**2 for u in U]) for j in range(3))
    check('raw component second moments bounded by19/192',h==Q(19,192))
    check('raw vector second moment is73/256',mean([(u.T*u)[0] for u in U])==Q(73,256))
    z=s.symbols('z',real=True)
    gainscale=(1,2,3,5,7,11)
    tt=[(u.T*v)[0] for u in U]
    G=[a*(1+t*t) for a,t in zip(gainscale,tt)]
    B=[g*t for g,t in zip(G,tt)]
    r=[s.cancel(-b/g) for b,g in zip(B,G)]
    check('different nonlinear sample gains all cancel from normalized data',all(rr==-t for rr,t in zip(r,tt)))
    raw_mean=s.expand(mean(r))
    check('source estimate before clipping has nonzero wedge feedback',raw_mean==-(offset.T*v)[0])
    Psi=-sum((u*rr for u,rr in zip(centered,r)),s.zeros(3,1))/6
    check('source-normalized map exactly fixed Gram times v',Psi==H*v)
    check('direct generic Jacobian matches fixed Gram',Psi.jacobian(x)==H)
    for k,(u,t,g) in enumerate(zip(U,tt,G)):
        kappa=1+2*t*(t+z)/(1+t*t)
        log=s.Matrix([s.diff(g,xi)/g for xi in x])
        error=(kappa-1)*u+(-t-z)*log
        check('sample derivative errors cancel for arbitrary source '+str(k),all(s.cancel(e)==0 for e in error))
    origin={xi:0 for xi in x}
    corner=dict(zip(x,(Q(1,8),-Q(1,8),Q(1,8))))
    check('origin source is unsaturated',raw_mean.subs(origin)==0)
    check('same connected box contains source saturation',raw_mean.subs(corner)==-Q(5,128)<-Q(1,100))
    check('centered moments cancel arbitrary clipped source algebraically',sum(centered,s.zeros(3,1))==s.zeros(3,1))
    T=Q(13,128);Z=Q(1,100);eps=T+Z
    check('uniform dot-product cap',max(sum(abs(t) for t in u) for u in U)/8==T)
    ratio=2*T*eps
    check('combined independent error bound below1/32',Q(9,16)*ratio+eps*2*T*Q(9,16)==Q(9,4)*T*eps<Q(1,32))
    check('both matrix norm square roots below9/16',3*h<Q(9,16)**2 and Q(73,256)<Q(9,16)**2)
    check('strong monotonicity lower conversion gives margin above1/16',Q(1,12)-Q(1,3)*Q(1,32)>Q(1,16))
    check('operator upper conversion below1/3',3*h+Q(9,16)*Q(1,32)<Q(1,3))
    m,L=Q(1,16),Q(1,3)
    alpha=m/L**2
    check('conditional projected step has strict squared contraction',1-2*alpha*m+alpha**2*L**2==Q(247,256)<1)
    A,g,b=s.symbols('A g b',positive=True)
    check('lower-envelope monotonicity derivative',s.diff(A-b*s.sqrt(A),A)==1-b/(2*s.sqrt(A)))
    p,d,K,eta=s.symbols('p d K eta',positive=True)
    check('physical source noise units cancel distance',s.cancel(d*eta/(d*K)-eta/K)==0)
    e=s.symbols('e0:6',real=True)
    noise_moment=sum((u*ee for u,ee in zip(centered,e)),s.zeros(3,1))/6
    # Independent finite-matrix certificate of the RMS inequality.
    C=s.Matrix.hstack(*centered)/6
    check('exact finite-matrix noise norm identity',C*C.T==H/6)
    check('three-coordinate centered sampling norm has exact floor',H.det()==Q(1,1728)>0)
    files=('paper/SOURCE_NORMALIZED_RESPONSE_2026_09_27.md',
        'experiments/source_normalized_response_2026_09_27.py',
        'paper/SOURCE_NORMALIZED_RESPONSE_INDEPENDENT_AUDIT_2026_09_27.md',
        'experiments/source_normalized_response_independent_audit_2026_09_27.py')
    report=dict(status='PASS',check_count=len(checks),checks=checks,
        generic_coordinates=3,generic_samples=6,generic_gram='I/12',
        generic_certified_margin='1/16',generic_certified_lipschitz='1/3',
        source_clipping_transitions_present=True,
        optical_states=0,optical_records=0,optical_expression_evaluations=0,
        optical_whole_region_criterion_verified=False,full18_recovery_proved=False,
        source_sha256={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in files})
    out=ROOT/'experiments/results/universal_attack_2026_09_27/source_normalized_response_independent_audit.json'
    out.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(status='PASS',checks=len(checks))))


if __name__=='__main__':main()
