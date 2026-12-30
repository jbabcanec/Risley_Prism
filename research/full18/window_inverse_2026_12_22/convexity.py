"""Uniform strict convexity for every one-active-wedge trajectory.

Bounds use rational majorants of a function and its first two derivatives
with respect to the active face angle in radians. No ray sampling.
"""
from fractions import Fraction as Q
from typing import NamedTuple


class B(NamedTuple):
    value: Q
    first: Q = Q(0)
    second: Q = Q(0)

    def __add__(self,b):
        return B(*(x+y for x,y in zip(self,b)))

    def __mul__(self,b):
        if not isinstance(b,B):
            return B(*(x*b for x in self))
        v,p,s=self
        y,d,h=b
        return B(v*y,p*y+v*d,s*y+2*p*d+v*h)

    def inv(self,lower):
        # Positive function with a known uniform lower bound.
        l=Q(lower)
        if not l>0:
            raise ArithmeticError("nonpositive denominator")
        return B(1/l,self.first/l**2,self.second/l**2+2*self.first**2/l**3)

    def root(self,lower_root):
        l=Q(lower_root)
        if not l>0 or l>1:
            raise ArithmeticError("unexpected root lower bound")
        return B(max(self.value,Q(1)),self.first/(2*l),
                 self.second/(2*l)+self.first**2/(4*l**3))


def bounds():
    r,n,q,p,A=map(Q,(".325","1.55",".050","9.4","20"))
    z0,z,K0,K1,S=map(Q,(".998",".971",".97","1.051",".89"))
    # Check the static ranges, independent of the viewing angle.
    t=Q(22,630)
    if not (5*(1-r*r)**2<4 and 2*(t/(1-t*t/2))**2<q*q
            and 50<(p-45*q/z0)**2 and p>45*q/z0
            and z0*z0+q*q<1 and z*z+(q+r*K1*(n-1))**2<1
            and S<z-r*(q+r*K1*(n-1))):
        raise ArithmeticError("prior bounds")
    for m in (Q(1),n):
        rhs=(m+1+(1+r*r)*K1*K1*(m-1))/(2*K1)+r*q
        if not (m*m-q*q>rhs*rhs and (1+Q(".026"))**2>1+2*m*r*q+(r*q)**2
                and K0*(m+1+r*q+Q(".026"))<m+1):
            raise ArithmeticError("angular bounds")
    # K = kick/(n-1), K' = K r c'/sqrt(discriminant).
    a=r*q/S
    K=B(K1,K1*a,K1*(a+a*a+(n+r*q)*a*a/S))
    c=B(q,q,q)
    # L = (e.p)/(1-r c/h). d = rL is the exit-plane shift.
    L=B(p,p,p)*(B(Q(1))+c*(r/z0)).inv(1-r*q/z0)
    b=K*(r*(n-1))
    diff=c*2+b
    # Q_out^2 - q^2 = b(2c+b). All downstream media include
    # at least the air axial margin, even when their indices vary.
    change=b*diff
    axial=B(n*n,change.first,change.second).root(z)
    inv=axial.inv(z)
    secant=inv*axial.inv(z+z0)*(1/z0)
    W=B(1+Q(6,A))+L*(r/A)
    g=W*K*inv
    j=W*K*diff*secant+L*((n+1)/(2*A*z0**3))
    lower=(1-r*L.value/A)*K0
    vt=lower-q*j.first
    minus_ar=lower-g.second-q*j.second
    # det(v,a) = vt*(-ar)+2*g'^2+g'*j''*s+j'*c*(2*g'+j''*s)
    det=vt*minus_ar-g.first*q*j.second-q*j.first*(2*g.first+q*j.second)
    return dict(K=K,L=L,axial=axial,g=g,j=j,lower=lower,vt=vt,minus_ar=minus_ar,det=det)


def check():
    z=bounds()
    if not (z["vt"]>Q(".78") and z["minus_ar"]>Q(".54") and z["det"]>Q(".40")):
        raise ArithmeticError("convexity margin lost")
    return True


if __name__=="__main__":
    check()
    for name,x in bounds().items():
        print(name,tuple(map(float,x)) if isinstance(x,B) else float(x))
