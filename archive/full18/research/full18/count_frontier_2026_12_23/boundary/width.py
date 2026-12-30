"""Rational interval proof of the sharp all-direction two-active diameter."""
from fractions import Fraction as F
from math import isqrt
from functools import lru_cache

S=1<<70
class I:
    __slots__=('l','h')
    def __init__(self,l,h):
        assert isinstance(l,int) and isinstance(h,int) and l<=h,(l,h)
        self.l,self.h=l,h
    def __repr__(a):
        return f"[{a.l/S:.8g},{a.h/S:.8g}]"
    def __add__(a,b):
        if type(b) is int: return I(a.l+b*S,a.h+b*S)
        return I(a.l+b.l,a.h+b.h)
    __radd__=__add__
    def __neg__(a):
        return I(-a.h,-a.l)
    def __sub__(a,b):
        return a+(-b)
    def __rsub__(a,b):
        return (-a)+b
    def __mul__(a,b):
        if type(b) is int: return I(a.l*b,a.h*b) if b>=0 else -(a*(-b))
        z=a.l*b.l,a.l*b.h,a.h*b.l,a.h*b.h
        return I(min(z)//S,-(-max(z)//S))
    __rmul__=__mul__
    def __truediv__(a,b):
        if type(b) is int: b=q(b)
        assert b.l>0
        return a*I(S*S//b.h,-(-S*S//b.l))
    def sqrt(a):
        assert a.l>0
        return I(isqrt(a.l*S),isqrt(a.h*S)+1)
    def cap(a,low,high):
        r=q(low,high)
        return I(max(a.l,r.l),min(a.h,r.h))

def q(lo,hi=None):
    return I(F(lo)*S//1,-(-F(lo if hi==None else hi)*S//1))

class D:
    __slots__=('v','d')
    def __init__(self,v,d):
        self.v,self.d=v,d
    def __repr__(a):
        return f"{a.v} d{a.d}"
    def __add__(a,b):
        if type(b) is int: return D(a.v+b,a.d)
        return D(a.v+b.v,a.d+b.d)
    __radd__=__add__
    def __neg__(a):
        return D(-a.v,-a.d)
    def __sub__(a,b):
        return a+(-b)
    def __rsub__(a,b):
        return (-a)+b
    def __mul__(a,b):
        if type(b) is int: return D(a.v*b,a.d*b)
        return D(a.v*b.v,a.v*b.d+a.d*b.v)
    __rmul__=__mul__
    def __truediv__(a,b):
        v=a.v/b.v
        return D(v,(a.d-v*b.d)/b.v)
    def sqrt(a):
        v=a.v.sqrt()
        return D(v,a.d/(2*v))
    def cap(a,lo,hi):
        return D(a.v.cap(lo,hi),a.d)
def sq(a):
    return a*a

def step(Q,u,r,n,i,tight):
    H=(n*n-Q).sqrt()
    I0=H-r*u
    if tight: I0=I0.cap('.981' if i==1 else '.893','1.63')
    R=(I0.v*I0.v-(1+r.v*r.v)*(n.v*n.v-1))
    if tight: R=R.cap('.797449' if i==1 else '.5625','2')
    W=R.sqrt()
    k=(n.v*n.v-1)/(I0.v+W)
    if tight:
        k=k.cap('0','.579' if i==1 else '.637')
    dk=(n.v*n.d+r.v*k*k*r.d-k*I0.d)/W
    b=r*D(k,dk)
    if tight: b=b.cap('.087','.188') if i==1 else b.cap('.106','.207')
    M=Q+b*(2*u+b)
    if tight: M=M.cap(0,'.056644' if i==1 else '.198025')
    return b,H,I0,M,(1-M).sqrt()

def support(layout,j=None,*,tight=True,terms=False,**vals):
    items={k:D(v,q(int(j==k))) for k,v in vals.items()}
    a,Q,c,d,y,u,v,l,m,r,s,n,N,g=map(items.get,'a Q c d y u v l m r s n N g'.split())
    z=(1-Q).sqrt()
    T=D(q(6),q(0))/z
    if layout==23: T=T+D(q(15),q(0))/z+D(q(3),q(0))/(g*g-Q).sqrt()
    b,H,A,Q1,z1=step(Q,u,r,n,1,tight)
    U=(3+r*(l+T*u))/A
    V=(18-H*U)/z1
    if layout==13: V=V+D(q(15),q(0))/z1+D(q(3),q(0))/(g*g-Q1).sqrt()
    p=v+b*y
    B,J,C,Q2,z2=step(Q1,p,s,N,2,tight)
    Y=(3+s*(m+(T+U)*v+V*p))/C
    Z=((218 if layout==12 else 203)-J*Y)/z2
    if layout==12: Z=Z+D(q(3),q(0))/(g*g-Q2).sqrt()
    if terms: return ((T+U+V+Y+Z).v,((V+Y+Z)*b).v,(Z*B).v)
    return (T+U)*a+(V+Y)*(a+b*c)+Z*(a+b*c+B*d)

def box():
    return dict(a=q('-.05','.05'),Q=q(0,'.0025'),c=q('.46',1),d=q('.51',1),
      y=q(0,1),u=q('-.05','.05'),v=q('-.05','.05'),
      l=q('-7.08','7.08'),m=q('-7.08','7.08'),r=q('.15','.325'),s=q('.166','.325'),
      n=q('1.254','1.55'),N=q('1.281','1.55'),g=q(1,'1.55'))

# r = tan(18 degrees). B = source momentum along diagonal at full tilt.
r=(1-q(2)/q(5).sqrt()).sqrt()
angle=q('3.1415926535','3.1415926536')/90
t0=angle*(1-sq(angle)/6+sq(sq(angle))/120-sq(angle)*sq(sq(angle))/5040)
t1=angle*(1-sq(angle)/6+sq(sq(angle))/120)
c0=1-sq(angle)/2+sq(sq(angle))/24-sq(angle)*sq(sq(angle))/720
c1=1-sq(angle)/2+sq(sq(angle))/24
tilt=q(2).sqrt()*I((t0/c1).l,(t1/c0).h)
B=tilt/(1+sq(tilt)).sqrt()
A=5*q(2).sqrt()

def optimal(layout):
    v=box()
    v.update(r=r,s=r,n=q('1.55'),N=q('1.55'))
    if layout==12: v['g']=q(1)
    return v

def aligned(layout,x,Q,P,key=None):
    z=optimal(layout)
    z.update(c=q(1),d=q(1),y=q(1),Q=Q)
    total=q(0)
    for i in (1,-1):
        z.update(a=x*i,u=x*i,v=x*i,l=P*i,m=P*i)
        val=support(layout,key,tight=False,**z)
        total+=val.v if key is None else val.d*(1 if key=='Q' else i)
    return total

def bounds(layout):
    z=box()
    for j in 'rs':
        assert support(layout,j,**z).d.l>8*S
    z.update(r=r,s=r)
    for j in 'nN':
        assert support(layout,j,**z).d.l>6*S
    z=optimal(layout)
    if layout==12:
        z['g']=q(1,'1.55')
        assert support(layout,'g',**z).d.h<0
    z=optimal(layout)
    a={k:support(layout,k,tight=False,**z).d for k in 'cdyuvlm'}
    for k in 'cd': assert a[k].l>35*S
    assert a['y'].l>0
    for k in 'uv': assert 0<a[k].l<=a[k].h<63*S
    for k in 'lm': assert max(-a[k].l,a[k].h)*1000<165*S
    assert 35-F('.05')*63-F('7.08')*F('.165')>30
    return a

def compare(layout):
    a=bounds(layout)
    # Gain <= 2*Kb eta² + 2*Kc Z² using (s+t)² <= 2(s²+t²).
    if layout==12:
        Kb=F(187)
        Kc=F('.00104')
        rows=[('c','u','l','41.61','62.31','.101','37.7'),
              ('d','v','m','39.49','54.29','.165','35.6')]
    else:
        Kb=F(265)
        Kc=F('.00182')
        rows=[('c','u','l',35,63,'.165',30),('d','v','m',35,63,'.165',30)]
    kb=kc=0
    for c,u,l,A0,B0,C0,D0 in rows:
        a0,b0,c0,d0=map(F,[A0,B0,C0,D0])
        assert a[c].l>a0*S and a[u].h<b0*S and max(-a[l].l,a[l].h)<c0*S
        assert a0-F('.05')*b0-F('7.08')*c0>d0
        kb+=b0*b0/d0
        kc+=c0*c0/d0
    assert kb<Kb and kc<Kc
    for p in (-A,A):
        assert aligned(layout,q(0,'.05'),q(0,'.0025'),p,'Q').l>160*S
    n=10000 if layout==12 else 400
    maximum=0
    for i in range(380 if layout==12 else 20):
        lo=F(i,n)
        hi=F(i+1,n)
        x=q(lo,hi)
        gain=q(2*Kb)*(sq(B)-sq(q(lo)))+q(2*Kc)*sq(A)
        for p in (-A,A):
            val=aligned(layout,x,sq(B),p)+gain
            maximum=max(maximum,val.h)
            assert val.h*100<18921*S,(layout,float(lo),p,val)
    if layout==12:
        for j in range(38,50):
            x=q(F(j,1000),F(j+1,1000))
            dx=sum(aligned(12,x,sq(B),-A,k) for k in 'auv')
            da=sum(aligned(12,x,sq(B),-A,k) for k in 'lm')
            assert dx.l>43*S and da.h*1000<-31*S
        assert 4*Kb*F('.05')<43 and 4*Kc*F('7.08')<F('.031')
    return maximum/S

@lru_cache(None)
def check(verbose=False):
    if not __debug__: raise RuntimeError("run without -O")
    assert B.h*20<S and B.l*1000>45*S
    assert r.l*10**6>324919*S and r.h*10**6<324920*S
    assert F('.087')/F('.579')>F('.15') and F('.106')/F('.637')>F('.166')
    assert F('.087')/(F('.325')*F('1.051'))>F('.254')
    assert F('.106')/(F('.325')*F('1.157'))>F('.281')
    assert F('.2944')-F('.207')>F('.46')*F('.188')
    assert F('.2944')-F('.188')>F('.51')*F('.207')
    assert 1+sq(tilt).h/F(S)<F('1.01')
    for layout in (12,13,23):
        other=compare(layout)
        if verbose: print("layout",layout,"other-region width upper",other)
    assert B.l*1000>38*S and A.h*100<708*S
    w=aligned(12,B,sq(B),-A)
    assert w.l*1000>189212*S and w.h*1000<189213*S
    extrema=[]
    for i in (1,-1):
        z=optimal(12)
        z.update(a=i*B,Q=sq(B),c=q(1),d=q(1),y=q(1),u=i*B,v=i*B,l=-i*A,m=-i*A)
        extrema.append(i*support(12,tight=False,**z).v)
    C=sum(extrema)/2
    # Radii around the midpoint of the two support spots.
    for y in (q(0,1),q(0),q(-1),q(1)):
        z=optimal(12)
        z.update(c=q(-1,1),d=q(-1,1),Q=sq(B),y=y)
        T,L,U=support(12,tight=False,terms=True,**z)
        h=T*B-C
        assert L.l>0 and U.l>0
        err=max(-h.l,h.h)
        if y.l==0:
            rho=(sq(L)+sq(U)+2*y*L*U).sqrt()
            assert rho.l-err>50*S
            if y.h==0: assert rho.h+err<73*S
        if y.l==S: assert (L+U).l-err>80*S
        if y.l==-S: assert max((L-U).h,(U-L).h)+err<19*S
    e=69*q(2).sqrt()-w/2
    assert e.l*100>297*S and e.h*100<298*S
    if verbose:
        print("integer-target infimum (mm)",e.l/S,e.h/S)
        print("maximum width (mm)",w.l/S,w.h/S)
    return w

def third():
    """Check the third-prism finite scan and perturbation margins in README.md."""
    if not __debug__: raise RuntimeError("run without -O")
    z,m,u,n=map(F,['.895','.445','.04','1.001'])
    c,K=F('.877'),F('.0012')
    assert F('18.5')+(15+F('.325')*F('18.5'))*F('.498')<29
    assert 3-29*u>F('1.8') and (3+29*u)/(1-u*m/z)<5
    assert z-u*m>c and c*c-(1+u*u)*(n*n-1)>F('.875')**2
    assert (n*n-1)/(c+F('.875'))<K
    assert (m+K*u)**2+z*z<1
    assert 5*m*(n*n-1)/(2*z**3)<F('.0032')
    assert F('.0032')+203*K*u/z**3<F('.017')
    assert 198*(n-1)*u-F('.0032')>F('.0047')
    assert F('.207')*F('1.104')<F('.23')
    assert 86+203*F('.23')/z**3<153
    assert m*F('.23')/z<F('.115') and F('.115')+u*F('.23')<F('.125')
    assert K*F('.125')/F('.875')<F('.00018')
    assert F('.23')+u*F('.00018')<F('.231')
    assert 5*(F('.115')/z+u*153/F('1.8')+F('.125')/c)<19
    assert 153+19+5*F('.23')/z**3+203*F('.231')/z**3<250
    assert (m+u*K)/z<F('.5')
    miss=F(250*22,7*500000)
    assert F('.0047')-miss>F('.002')
    assert F('.708')+F(86*44,7*256)+F('.017')+miss<F('2.97')-F('.002')

if __name__=='__main__':
    check(True)
    third()
