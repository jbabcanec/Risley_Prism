"""Exact source-normalization algebra and explicitly nonoptical controls.

No optical module, record, state, derivative evaluator or contractor is used.
"""
from fractions import Fraction as F
from itertools import product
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
    def zero(label,value):check(label,s.simplify(value)==0)
    R=s.Rational

    v=s.symbols('v',real=True);d=s.symbols('d',positive=True);Y=s.symbols('Y',real=True)
    B=s.Function('B')(v);G=s.Function('G')(v);z=s.Function('z')(v)
    r=(Y-B)/(d*G);rho=r-z
    normalized_derivative=(s.diff(B,v)+d*z*s.diff(G,v))/(d*G)
    log_derivative=s.diff(G,v)/G
    zero('exact data quotient derivative with arbitrary retained source',
         -s.diff(r,v)-normalized_derivative-rho*log_derivative)
    zero('source dependence of the two derivative terms cancels exactly',
         s.diff(normalized_derivative+rho*log_derivative,z))
    w0,w1=s.symbols('w0 w1');weights=(w0,w1,-w0-w1)
    rr=[s.Function('r'+str(j))(v) for j in range(3)]
    centered=-sum(a*(value-z) for a,value in zip(weights,rr))
    zero('any scalar source estimator cancels from centered moments',
         centered+sum(a*value for a,value in zip(weights,rr)))
    zero('no source-estimator derivative survives',
         s.diff(centered,v)+sum(a*s.diff(value,v) for a,value in zip(weights,rr)))

    # Free weighted norm identities behind the criterion; no random probing.
    x0,x1,y0,y1=s.symbols('x0 x1 y0 y1',real=True)
    zero('Cauchy error form has exact square slack',
         (x0*x0+x1*x1)*(y0*y0+y1*y1)-(x0*y0+x1*y1)**2
         -(x0*y1-x1*y0)**2)
    A,g,b=s.symbols('A g b',positive=True)
    zero('relative error conversion identity',
         A-b*s.sqrt(A)-(1-b/s.sqrt(g))*A
         -b*s.sqrt(A)*(s.sqrt(A/g)-1))

    # Distinct nonlinear two-coordinate family. All targets are abstract zero.
    signs=tuple(product((-1,1),repeat=2))
    U=[s.Matrix([R(a,2),R(b,2)]) for a,b in signs]
    x,y=s.symbols('x y',real=True);point=s.Matrix([x,y])
    scales=[R(1,64) if a==b else R(1) for a,b in signs]
    t=[(u.T*point)[0] for u in U]
    gains=[a*(1+tt*tt)**2 for a,tt in zip(scales,t)]
    beta=[gg*tt for gg,tt in zip(gains,t)]
    normalized=[s.cancel(-bb/gg) for bb,gg in zip(beta,gains)]
    check('positive polynomial gain keeps its exact square factor',all(a>0 for a in scales))
    check('normalized record cancels every nonlinear gain',all(value==-tt for value,tt in zip(normalized,t)))
    check('unweighted design is exactly centered',sum(U,s.zeros(2,1))==s.zeros(2,1))
    check('normalized mean source is zero on the entire region',s.simplify(sum(normalized)/4)==0)
    Psi=-sum((u*value for u,value in zip(U,normalized)),s.zeros(2,1))/4
    H=sum((u*u.T for u in U),s.zeros(2))/4
    check('fixed generic Gram is one-quarter identity',H==s.eye(2)/4)
    check('normalized moment map is globally linear despite nonlinear gains',Psi==point/4)
    check('normalized Jacobian independently differentiated',Psi.jacobian((x,y))==s.eye(2)/4)
    kappas=[1+4*tt*tt/(1+tt*tt) for tt in t]
    logs=[s.Matrix([s.diff(gg,q)/gg for q in (x,y)]) for gg in gains]
    E_ratio=sum((u*u.T*(kk-1) for u,kk in zip(U,kappas)),s.zeros(2))/4
    E_residual=sum((u*rr*ll.T for u,rr,ll in zip(U,normalized,logs)),s.zeros(2))/4
    check('the two seemingly adverse derivative errors cancel entrywise',
          all(s.cancel(value)==0 for value in E_ratio+E_residual))
    check('opposite rows preserve gain equality for the atan comparison',
          all(s.expand(gains[k]-gains[signs.index((-a,-b))])==0 for k,(a,b) in enumerate(signs)))
    check('opposite rows reverse beta exactly',
          all(s.expand(beta[k]+beta[signs.index((-a,-b))])==0 for k,(a,b) in enumerate(signs)))
    # At the origin, S=G; this alone lower-bounds every global spread ratio.
    source_slopes=[gg.subs({x:0,y:0}) for gg in gains]
    check('atan source spread is at least64',max(source_slopes)/min(source_slopes)==64)
    tt=s.symbols('t',real=True)
    zero('ratio radius bound by a nonnegative factor on |t|<=1/4',
         R(4,17)-4*tt*tt/(1+tt*tt)
         -4*(1-16*tt*tt)/(17*(1+tt*tt)))
    check('gain logarithmic derivative increases over the declared t range',
          s.diff(4*tt/(1+tt*tt),tt).subs(tt,R(1,4))>0)
    check('exact maximum logarithmic derivative square cap',
          (4*R(1,4)/(1+R(1,4)**2))**2*R(1,2)==R(128,289))
    radius=R(4,17);h=R(1,4);g=R(1,4);epsilon=R(1,4);ell=s.sqrt(128)/17
    bb=s.sqrt(h*2*radius**2)+epsilon*ell
    zero('regional error constant is4sqrt2/17',bb-4*s.sqrt(2)/17)
    check('new fixed-Gram criterion has a strict rational margin',bb**2<R(3,8)**2)
    check('whole-region strong monotonicity margin exceeds1/16',g-s.sqrt(g)*R(3,8)==R(1,16))
    old=64*h/g*2*radius**2
    check('old independent source-window criterion necessarily fails',old==R(2048,289)>7)
    check('new operator upper bound can use rational1',2*h+s.sqrt(2*h)*R(3,8)<1)

    # Noise identities and native source endpoints, still purely algebraic.
    gain_floor=F(16,145)**3;old_exact=gain_floor/F(1682)
    check('seven-degree gain floor gives source-noise factor3048625/4096',1/gain_floor==F(3048625,4096))
    check('normalization removes exact crude atan amplification1682',(1/old_exact)/(1/gain_floor)==1682)
    check('normalized source factor is below old rounded2power21',1/gain_floor<2**21)
    eta=s.symbols('eta',nonnegative=True);K=s.symbols('K',positive=True)
    zero('physical source noise cancels normalization distance',d*(eta/(d*K))-eta/K)
    for value in (R(-8),R(-5),R(-1),R(0),R(5),R(9)):
        clipped=min(R(5),max(R(-5),value))
        check('clipping keeps native endpoint '+str(value),-5<=clipped<=5)
        check('clipping cannot increase error to any native reference '+str(value),
              all(abs(clipped-reference)<=abs(value-reference) for reference in (R(-5),R(-2),R(3),R(5))))

    # All18 affine transfer: no d,g or either source is fixed by these identities.
    dd,gg,px,py=s.symbols('distance gap source_x source_y',real=True)
    K0,K1=s.symbols('K0 K1',positive=True)
    beta0,beta1,T0,T1,J0,J1,Y0,Y1=s.symbols('b0 b1 T0 T1 J0 J1 Y0 Y1',real=True)
    w0=Y0-beta0-T0*dd-J0*gg;w1=Y1-beta1-T1*dd-J1*gg
    F0=beta0+T0*dd+J0*gg+K0*px
    F1=beta1+T1*dd+J1*gg+K1*px
    zero('same-axis sources cancel without fixing geometry',w0/K0-w1/K1-((Y0-F0)/K0-(Y1-F1)/K1))
    zero('normalized pair is exactly old division-free pair scaled positively',w0/K0-w1/K1-(K1*w0-K0*w1)/(K0*K1))
    cross=beta1+T1*dd+J1*gg+K1*py
    zero('cross-axis cancellation would leave distinct source difference',
         ((Y0-F0)/K0-(Y1-cross)/K1)-(w0/K0-w1/K1)-(py-px))
    check('normalized geometry equations remain affine in both unknowns',
          s.diff(w0/K0-w1/K1,dd,2)==0 and s.diff(w0/K0-w1/K1,gg,2)==0)

    paths=('paper/SOURCE_NORMALIZED_RESPONSE_2026_09_27.md',
        'experiments/source_normalized_response_2026_09_27.py',
        'paper/SEVEN_DEGREE_SOURCE_COVARIANCE_2026_09_27.md',
        'paper/OUTSIDE_GLOBAL_GEOMETRY_2026_09_17.md',
        'paper/ATTACK_GLOBAL_EXCLUSION_2026_09_17.md',
        'risley_lattice/source_first_contraction.py')
    report=dict(status='PASS',check_count=len(checks),checks=checks,
        source_sha256={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in paths},
        generic_fixed_Gram='I/4',generic_normalized_Jacobian='I/4',
        generic_certified_m_lower='1/16',generic_old_window_eta_squared='2048/289',
        native_fixed_wedge_source_noise_multiplier=str(1/gain_floor),
        native_seven_degree_covariance_or_normalized_criterion_verified=False,
        exact_old_fiber_projection_claimed_new=False,
        actual_optical_data_or_expressions_evaluated=0,optical_derivative_boxes=0,
        full18_recovery_proved=False,
        scope='Regional fixed-fiber normalized residual theorem and generic exact controls only.')
    output=ROOT/'experiments/results/universal_attack_2026_09_27/source_normalized_response.json'
    output.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'status':'PASS','check_count':len(checks)}))


if __name__=='__main__':main()
