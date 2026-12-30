"""Endpoint direction enclosures on a proved positive transmitted branch."""
from fractions import Fraction as F


def monotone_prism_bounds(ctx,n,air,s,*,label=''):
    I=ctx.interval
    margins={}
    def square(x):
        lo,hi=x.lower,x.upper
        return I(0 if lo<=0<=hi else min(lo*lo,hi*hi),max(lo*lo,hi*hi))
    def positive(x,name):
        key=label+name
        margins[key]=min(margins.get(key,x.lower),x.lower)
        if x.lower<=0:
            raise ValueError('Unresolved physical margin: '+key)
        return x
    def intersection(*values):
        lo,hi=max(x.lower for x in values),min(x.upper for x in values)
        if lo>hi:
            raise ValueError('Inconsistent exact direction bounds')
        return I(lo,hi)
    def corner(aa,nn,ss):
        ai,ni,si=I(aa),I(nn),I(ss)
        ci,Bi=(1-square(si)).sqrt(),(ni*ni-square(ai)).sqrt()
        qi=ai*ci+Bi*si
        Ri=positive(1-square(qi),'corner_TIR_squared').sqrt()
        return qi,qi*ci-Ri*si,qi*si+Ri*ci
    def delta_corner(nn,qq):
        ni,qi=I(nn),I(qq)
        denom=(ni*ni-square(qi)).sqrt()+(1-square(qi)).sqrt()
        return (ni*ni-1)/denom,1/denom
    c=positive(1-square(s),'face_cosine_squared').sqrt()
    Vin=positive(1-square(air),'incoming_vertical_squared').sqrt()
    B=positive(n*n-square(air),'glass_vertical_squared').sqrt()
    T=positive(B*c-air*s,'internal_normal')
    # T>0 proves q and outgoing ANGLE increase with incoming air and s.
    # Their index derivatives have sign(s); choose n at each extremum.
    nl=n.upper if s.lower<0 else n.lower
    nh=n.upper if s.upper>0 else n.lower
    qlo,ulo,vlo=corner(air.lower,nl,s.lower)
    qhi,uhi,vhi=corner(air.upper,nh,s.upper)
    q=intersection(air*c+B*s,I(qlo.lower,qhi.upper))
    R=positive(1-square(q),'exit_TIR_margin').sqrt()
    T=intersection(T,positive(n*n-square(q),'internal_normal_squared').sqrt())
    abslo=F(0) if q.lower<=0<=q.upper else min(abs(q.lower),abs(q.upper))
    abshi=max(abs(q.lower),abs(q.upper))
    dlow,_=delta_corner(n.lower,abslo)
    dhigh,_=delta_corner(n.upper,abshi)
    _,unitlow=delta_corner(n.upper,abslo)
    _,unithigh=delta_corner(n.lower,abshi)
    inverse_TR=intersection(1/(T+R),I(unitlow.lower,unithigh.upper))
    Delta=intersection((n*n-1)*inverse_TR,I(dlow.lower,dhigh.upper))
    # theta=asin(q)-asin(s) lies in(-pi,pi). Positive cosine at its
    # extrema puts the entire monotone angle range inside(-pi/2,pi/2).
    # The fallback instead proves forward cosine on the whole rectangle.
    endpoint_cosine=min(vlo.lower,vhi.lower)
    forward=(I(endpoint_cosine,1) if endpoint_cosine>0 else
        positive(q*s+R*c,'fallback_forward_vertical'))
    outgoing=intersection(air+s*Delta,I(ulo.lower,uhi.upper))
    V=intersection(positive(1-square(outgoing),'outgoing_vertical_squared').sqrt(),
        forward,q*s+R*c)
    positive(V,'forward_exit_vertical')
    positive(T/(B*c),'propagation_denominator')
    return dict(c=c,Vin=Vin,B=B,q=q,T=T,R=R,Delta=Delta,
        inverse_TR=inverse_TR,outgoing=outgoing,V=V,physical_margins=margins)
