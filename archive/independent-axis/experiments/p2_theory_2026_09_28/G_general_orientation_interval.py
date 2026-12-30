"""Computer-assisted proof of the G3 rational curvature inequality.

This does not evaluate an optical forward model or fit an observation.
All boxes describe the variables of an explicitly stated rational function.
Only a completed covering proof establishes positivity. A negative enclosure
refutes the proposed inequality; an unresolved box proves neither sign.

Arithmetic contract: correctly rounded IEEE binary64 +,-,*,/; nextafter
encloses each primitive operation. No transcendental or BLAS operation.
"""
from dataclasses import dataclass
from fractions import Fraction
from math import nextafter, inf, comb
from itertools import product
import argparse


def down(x): return nextafter(x, -inf)
def up(x): return nextafter(x, inf)


@dataclass(frozen=True)
class I:
    lo: float
    hi: float

    @staticmethod
    def lift(x):
        return x if isinstance(x, I) else I(float(x), float(x))

    def __add__(a, b):
        if isinstance(b,P): return NotImplemented
        b=I.lift(b); return I(down(a.lo+b.lo), up(a.hi+b.hi))
    __radd__=__add__
    def __neg__(a): return I(-a.hi, -a.lo)
    def __sub__(a,b): return a+-I.lift(b)
    def __rsub__(a,b): return I.lift(b)+-a
    def __mul__(a,b):
        if isinstance(b,P): return NotImplemented
        b=I.lift(b)
        v=(a.lo*b.lo,a.lo*b.hi,a.hi*b.lo,a.hi*b.hi)
        return I(down(min(v)),up(max(v)))
    __rmul__=__mul__
    def __truediv__(a,b):
        b=I.lift(b)
        if b.lo<=0<=b.hi: raise ZeroDivisionError
        return a*I(down(1/b.hi),up(1/b.lo))
    def __rtruediv__(a,b): return I.lift(b)/a
    def __pow__(a,n):
        assert isinstance(n,int) and n>=0
        if n==0: return I(1,1)
        if n==1: return a
        if n==2:
            hi=max(a.lo*a.lo,a.hi*a.hi)
            lo=0 if a.lo<=0<=a.hi else min(a.lo*a.lo,a.hi*a.hi)
            return I(max(0,down(lo)),up(hi))
        return (a**(n//2))**2*(a if n%2 else 1)


class P:
    """Power polynomial in three unit-cube variables; interval coefficients."""
    def __init__(self,c): self.c=c
    @staticmethod
    def lift(x): return x if isinstance(x,P) else P({(0,0,0):I.lift(x)})
    def __add__(a,b):
        b=P.lift(b);c=dict(a.c)
        for k,v in b.c.items():c[k]=c.get(k,I(0,0))+v
        return P(c)
    __radd__=__add__
    def __neg__(a):return P({k:-v for k,v in a.c.items()})
    def __sub__(a,b):return a+-P.lift(b)
    def __rsub__(a,b):return P.lift(b)+-a
    def __mul__(a,b):
        b=P.lift(b);c={}
        for i,x in a.c.items():
            for j,y in b.c.items():
                k=tuple(u+v for u,v in zip(i,j));c[k]=c.get(k,I(0,0))+x*y
        return P(c)
    __rmul__=__mul__
    def __truediv__(a,b):
        assert not isinstance(b,P)
        return P({k:v/b for k,v in a.c.items()})
    def __pow__(a,n):
        if n==0:return P.lift(1)
        if n==1:return a
        return a*a**(n-1)


TRANSFORMS={}


def bernstein_coefficients(poly):
    degrees=tuple(max(k[i] for k in poly.c) for i in range(3))
    key=tuple(sorted(poly.c))
    if key not in TRANSFORMS:
        rows={}
        for index in product(*(range(n+1) for n in degrees)):
            row=[]
            for powers in key:
                if any(k>i for k,i in zip(powers,index)):continue
                weight=Fraction(1)
                for k,i,n in zip(powers,index,degrees):weight*=Fraction(comb(i,k),comb(n,k))
                row.append((powers,I(down(float(weight)),up(float(weight)))))
            rows[index]=row
        TRANSFORMS[key]=rows
    result={}
    for index,row in TRANSFORMS[key].items():
        value=I(0,0)
        for powers,w in row:value+=poly.c[powers]*w
        result[index]=value
    return result,degrees


def bernstein_subdivide(coefs,degrees,k):
    left={};right={};others=[i for i in range(3) if i!=k]
    for fixed in product(*(range(degrees[i]+1) for i in others)):
        index=[0,0,0]
        for i,v in zip(others,fixed):index[i]=v
        chain=[]
        for j in range(degrees[k]+1):index[k]=j;chain.append(coefs[tuple(index)])
        lv=[chain[0]];rv=[chain[-1]]
        while len(chain)>1:
            chain=[(a+b)/2 for a,b in zip(chain,chain[1:])]
            lv.append(chain[0]);rv.append(chain[-1])
        rv.reverse()
        for j,(a,b) in enumerate(zip(lv,rv)):
            index[k]=j;left[tuple(index)]=a;right[tuple(index)]=b
    return left,right


def bernstein_range(poly):
    initial,degrees=bernstein_coefficients(poly)
    pending=[(initial,0)];lower=inf;upper=-inf
    while pending:
        coefs,depth=pending.pop()
        lo=min(x.lo for x in coefs.values());hi=max(x.hi for x in coefs.values())
        if lo>0 or depth>=6:
            lower=min(lower,lo);upper=max(upper,hi);continue
        l,r=bernstein_subdivide(coefs,degrees,depth%3)
        pending.extend(((l,depth+1),(r,depth+1)))
    return I(lower,upper)


def curvature(box):
    T,f,h,r,g,p=box
    # Preserve the shared distance: g,p are native gap and source position.
    # Their normalized versions must use the SAME r=1/d.
    g=g*r;p=p*r
    S=1+T*T
    n2=((h+1)**2+T*T)/S
    hp=h*(h+2)*T/((h+1)*S)
    tau=T/(h+1)
    taup=n2/(h+1)**3
    taupp=-3*n2*(n2-1)*T/(h+1)**5
    Q1=p+(6+3/(f+1))*r*T
    q=Q1+g*T+3*r*tau
    v=g+3*r*taup-Q1*T/((f+1)*S)
    w=Q1*(-2+T*T*(f+2)*(f-1)/(f+1)**2)/(f*S*S)+3*r*taupp
    b=S*h
    bp=T*h*(3*h+4)/(h+1)
    bpp=h*(3*h+4)/(h+1)+T*T*h*(h+2)*(3*h*h+6*h+4)/((h+1)**3*S)
    c=S*T*h*(3*h+2)/2
    cp=((1+3*T*T)*h*(3*h+2)+S*T*(6*h+2)*hp)/2
    e=tau-T
    ep=taup-1
    epp=taupp
    H=1+T*T+T*T/(h+1)**2
    Hprime=2*T+2*T/(h+1)**2-2*T*T*hp/(h+1)**3
    ell2=-h*H
    ell2p=-hp*H-h*Hprime
    B=q*e+b
    E=q*ell2+c
    Bp=v*e+q*ep+bp
    Ep=v*ell2+q*ell2p+cp
    Bpp=w*e+2*v*ep+q*epp+bpp
    return (((1+v)*Ep-B*Bpp/2)*(1+v)*B
            -Bp*((1+v)**2*E-B*B*w/2))/(h*h)


def rational_interval(lo,hi):
    return I(down(float(Fraction(lo))),up(float(Fraction(hi))))


def split(box,k):
    a=box[k];mid=(a.lo+a.hi)/2
    assert a.lo<mid<a.hi
    left=list(box);right=list(box)
    left[k]=I(a.lo,mid);right[k]=I(mid,a.hi)
    return tuple(left),tuple(right)


def prove(limit):
    # Reflection permits T>=0; the p interval retains both signs.
    domain=tuple(rational_interval(*p) for p in (
        ('0','1/2'),('3/10','1'),('3/10','1'),
        ('1/200','1/50'),('2','15'),('-5','5')))
    pending=[(domain,0)];done=0;lower=inf
    while pending and done<limit:
        box,depth=pending.pop();value=curvature(box);done+=1
        if value.lo>0:
            lower=min(lower,value.lo);continue
        if value.hi<0:
            print('NEGATIVE ENCLOSURE: proposed enlarged-box inequality is false.')
            print('box=',[(b.lo,b.hi) for b in box])
            print('enclosure=',value);return False
        best=None
        for k in range(6):
            l,r=split(box,k);vl,vr=curvature(l),curvature(r)
            score=max(vl.hi-vl.lo,vr.hi-vr.lo)
            if best is None or score<best[0]:best=(score,l,r)
        pending.extend(((best[1],depth+1),(best[2],depth+1)))
    if pending:
        print('INCONCLUSIVE: covering proof did not finish within its work limit.')
        return False
    print('PROVED on the declared enlarged box; lower bound:',lower)
    return True


def prove_bernstein(limit):
    domain=tuple(rational_interval(*p) for p in (
        ('0','1/2'),('3/10','1'),('3/10','1')))
    geometry=[]
    for i,(lo,hi) in enumerate((('1/200','1/50'),('2','15'),('-5','5'))):
        lo=Fraction(lo);width=Fraction(hi)-lo;k=[0,0,0];k[i]=1
        geometry.append(P({(0,0,0):rational_interval(lo,lo),
                           tuple(k):rational_interval(width,width)}))
    def value(box):return bernstein_range(curvature((*box,*geometry)))
    pending=[(domain,0)];lower=inf;visited=0
    while pending and visited<limit:
        box,depth=pending.pop();out=value(box);visited+=1
        if out.lo>0:lower=min(lower,out.lo);continue
        # A negative Bernstein upper bound refutes positivity on this box.
        if out.hi<0:
            print('NEGATIVE ENCLOSURE:',box,out);return False
        weights=(2,1/10,1)
        k=max(range(3),key=lambda i:weights[i]*(box[i].hi-box[i].lo))
        l,r=split(box,k);pending.extend(((l,depth+1),(r,depth+1)))
    if pending:
        print('INCONCLUSIVE Bernstein covering proof; remaining depth:',pending[-1][1])
        print('remaining box:',pending[-1][0]);return False
    assert Fraction.from_float(lower)>Fraction(1,100000)
    print('PROVED by interval Bernstein enclosure; lower bound:',lower)
    print('Certified rational floor: 1/100000.')
    return True


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--max-boxes',type=int,default=20000)
    ap.add_argument('--bernstein',action='store_true')
    args=ap.parse_args()
    (prove_bernstein if args.bernstein else prove)(args.max_boxes)
