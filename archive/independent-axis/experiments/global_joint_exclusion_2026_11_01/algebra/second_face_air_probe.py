"""X-comparison second-face proof probe in a nonrecursive air-ray chart."""
from fractions import Fraction as F
from functools import lru_cache
from math import prod
from pathlib import Path
import json,time
from last_face_monotonicity import square
from risley_lattice.validated_arithmetic import DyadicContext


@lru_cache(maxsize=8)
def face_constants(bits):
    s,c=DyadicContext(bits).sincos_turns(F(18,360))
    return s.upper,c.lower


def enclosure(cell,bits=80):
    I=DyadicContext(bits).interval;S,clo=face_constants(bits)
    x,y,z,n,N=[I(*p) for p in cell]
    def intersect(a,lo,hi):
        lo=max(a.lower,lo);hi=min(a.upper,hi)
        return None if lo>hi else I(lo,hi)
    def meet(a,b):return intersect(a,b.lower,b.upper)
    v1=(1-square(x)).sqrt();v2=(1-square(y)).sqrt();v3=(1-square(z)).sqrt()
    def stage(a,u,ng,vin,v,eps,gain):
        nsq=square(ng);kap=nsq-1;B=(nsq-square(a)).sqrt();du=u-a
        w=intersect(B-v,clo*(ng.lower-1),ng.upper)
        if w is None:return None
        delta=(square(w)+square(du)).sqrt()
        upper=(kap+eps*eps).sqrt().upper-eps
        delta=intersect(delta,ng.lower-1,upper)
        if delta is None:return None
        s=intersect(du/delta,-S,S);c=intersect(w/delta,clo,F(1))
        if s is None or c is None:return None
        E=intersect((B*v+a*u-1)/delta,eps,F(1))
        if E is None:return None
        E=meet(E,(kap-square(delta))/(2*delta))
        if E is None:return None
        D=meet(E+delta,(kap+square(delta))/(2*delta))
        if D is None:return None
        D=meet(D,(kap+square(E)).sqrt())
        if D is None:return None
        D=intersect(D,kap.sqrt().lower,ng.upper)
        if D is None:return None
        q=intersect((B*u-a*v)/delta,-(1-I(eps*eps)).sqrt().upper,(1-I(eps*eps)).sqrt().upper)
        if q is None:return None
        q=meet(q,c*a+s*B)
        if q is None:return None
        E=meet(E,c*v-s*u);D=meet(D,c*B-s*a)
        if E is None or D is None:return None
        A=intersect(B*E/(v*D),F(0),gain)
        if A is None:return None
        qs=square(q);ql=qs.lower;qh=min(qs.upper,1-eps*eps)
        if ql>qh:return None
        nl,nh=ng.lower*ng.lower,ng.upper*ng.upper
        ratio=I((1-qh)/(nh-qh),(1-ql)/(nl-ql))
        ratio=meet(ratio,square(E/D))
        if ratio is None:return None
        nratio=I(nh*(1-qh)/(nh-qh),nl*(1-ql)/(nl-ql))
        k=square(B)*ratio*v/(vin*vin*vin)
        W=kap*(square(q)*v/(D*D*D)+c/(D*(D+E)))
        W=intersect(W,F(0),(B/D).upper)
        if W is None:return None
        J=meet(-s*W,s*(nratio*v-B)/D)
        if J is None:return None
        R=3*nratio*v/B
        C=B*(s*D+q*E*v)/square(D)
        return A,k,J,R,C,a/B,u/v
    first=stage(x,y,n,v1,v2,F(1,6),F(16,15))
    if first is None:return None
    second=stage(y,z,N,v2,v3,F(2,5),F(6,5))
    if second is None:return None
    A,_,_,_,C,g2,T2=first;_,k,J,R,_,g3,_=second;T1=x/v1
    M=J*A-k*C;Lg=k+M*T1+J*T2
    Lg=meet(Lg,k*(1-C*T1)+J*(A*T1+T2))
    if Lg is None:raise ArithmeticError('Equivalent gap intervals disjoint')
    source=M*(I(F(-181,20),F(181,20))+3*g2)
    gap=(2 if Lg.lower>=0 else 15)*Lg.lower
    return 50+source.lower+gap+3*(J*g3).lower+R.lower


def probe(limit=20000,seconds=40,bits=80):
    root=((F(0),F(4,5)),(F(-24,25),F(24,25)),(F(-15,16),F(15,16)),(F(1.3),F(1.8)),(F(1.3),F(1.8)))
    stack=[root];visited=proved=invalid=0;minimum=None;volume=F(0);start=time.perf_counter()
    while stack and visited<limit and time.perf_counter()-start<seconds:
        cell=stack.pop();value=enclosure(cell,bits);visited+=1
        if value is None:invalid+=1;volume+=prod(b-a for a,b in cell);continue
        if value>0:
            proved+=1;minimum=value if minimum is None else min(minimum,value);volume+=prod(b-a for a,b in cell);continue
        j=max(range(5),key=lambda i:(2,2,2,1,1)[i]*(cell[i][1]-cell[i][0])/(root[i][1]-root[i][0]))
        mid=sum(cell[j])/2;left,right=list(cell),list(cell);left[j]=(cell[j][0],mid);right[j]=(mid,cell[j][1]);stack.extend((tuple(right),tuple(left)))
    return dict(visited=visited,proved=proved,nonphysical=invalid,pending=len(stack),closed_fraction=float(volume/prod(b-a for a,b in root)),
        minimum_closed_lower=None if minimum is None else float(minimum),seconds=time.perf_counter()-start,complete=not stack,global_recovery_proved=False)


if __name__=='__main__':
    report=probe();path=Path(__file__).with_suffix('.json')
    if path.exists():raise FileExistsError(path)
    path.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)
