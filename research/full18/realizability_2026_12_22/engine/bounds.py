"""Integer interval kernels for the exact three-stage model.

Endpoints are integers scaled by 2**bits. All divisions round outwards.
One implementation serves both point replay and the outer branch cover.
"""
from fractions import Fraction as Q
from functools import lru_cache
from math import factorial, isqrt


class Impossible(Exception):
    """Every ray in a box fails a physical condition."""


class Wide(Exception):
    """A denominator cannot yet be signed. Keep this box."""


class I:
    __slots__ = ("l","h","b")

    def __init__(self,l,h,b):
        if h < l:
            raise Impossible
        self.l,self.h,self.b = l,h,b

    def __neg__(self):
        return I(-self.h,-self.l,self.b)

    def __add__(self,v):
        if type(v) is int:
            t = v << self.b
            return I(self.l+t,self.h+t,self.b)
        return I(self.l+v.l,self.h+v.h,self.b)

    __radd__ = __add__

    def __sub__(self,v):
        if type(v) is int:
            return self+(-v)
        return I(self.l-v.h,self.h-v.l,self.b)

    def __rsub__(self,v):
        return (-self)+v

    def __mul__(self,v):
        a,b,n = self.l,self.h,self.b
        if type(v) is int:
            return I(a*v,b*v,n) if v>=0 else I(b*v,a*v,n)
        c,d = v.l,v.h
        if a>=0 and c>=0:
            return I(a*c >> n, -(-b*d >> n),n)
        p,q,r,s = a*c,a*d,b*c,b*d
        return I(min(p,q,r,s) >> n,-(-max(p,q,r,s) >> n),n)

    __rmul__ = __mul__

    def sq(self):
        a,b,n = self.l,self.h,self.b
        return I(0 if a<=0<=b else min(a*a,b*b) >> n,-(-max(a*a,b*b) >> n),n)

    def inv(self):
        if self.h<=0:
            raise Impossible
        if self.l<=0:
            raise Wide
        t = 1 << (2*self.b)
        return I(t//self.h,-(-t//self.l),self.b)

    def __truediv__(self,v):
        return self*v.inv()

    def root(self):
        if self.h<0:
            raise Impossible
        a,b = max(0,self.l)<<self.b, self.h<<self.b
        return I(isqrt(a),isqrt(b-1)+1 if b else 0,self.b)

    def clip(self,l,h):
        return I(max(l,self.l),min(h,self.h),self.b)


class Arithmetic:
    def __init__(self,bits):
        self.bits = bits
        self.S = 1<<bits
        self.one = self.iv(1)
        self.pi = self.atan_inv(5)*16-self.atan_inv(239)*4
        self.halfpi = self.pi*self.iv(Q(1,2))
        # |x|<=1 after quadrant reduction. Use degree 2k for cosine
        # and 2k+1 for sine. Remainders are <= one unit.
        k = 1
        while factorial(2*k+1) < self.S:
            k += 1
        self.coeffs = tuple((self.iv(Q((-1)**i,factorial(2*i))),
                             self.iv(Q((-1)**i,factorial(2*i+1)))) for i in range(k,0,-1))
        self.full = I(-self.S,self.S,bits)
        self.rad = self.tan(Q(1,20))
        self.beam = {"december":self.tan(Q(1,180)),"october":self.tan(Q(5,72))}
        self.kmax = tuple(self.iv(Q(k,1000)) for k in (1051,1157,1390))
        self.qmax = tuple(self.iv(Q(k,10000)).h for k in (2380,4450,6935))
        self.zmin = tuple(self.iv(Q(k,1000)).l for k in (971,895,720))

    def iv(self,x,y=None):
        if y is None:
            y=x
        return I((x.numerator<<self.bits)//x.denominator,
                 -((-y.numerator<<self.bits)//y.denominator),self.bits)

    def atan_inv(self,n):
        s,t,j = Q(0),Q(1,n),1
        while abs(t)*self.S > 1:
            s += t
            t *= Q(-j,(j+2)*n*n)
            j += 2
        return self.iv(min(s,s+t),max(s,s+t))

    def tan(self,turns):
        c,s = self.rotation(turns)
        return s/c

    def rotation(self,turns,radius=0):
        """Return (cos,sin). Radius is in turns about the exact rational center."""
        if radius>=Q(1,4):
            return self.full,self.full
        q = round(4*turns)
        rem = 4*turns-q
        if rem:
            x = self.iv(rem)*self.halfpi
            sq = x.sq()
            c,s = self.coeffs[0]
            for a,b in self.coeffs[1:]:
                c,s = a+c*sq,b+s*sq
            pad = I(-1,1,self.bits)
            c,s = 1+c*sq+pad,x*(1+s*sq)+pad
        else:
            c,s = self.one,self.iv(0)
        c,s = ((c,s),(-s,c),(-c,-s),(s,-c))[q%4]
        if radius:
            delta = (self.pi*self.iv(radius)*2).h
            pad = I(-delta,delta,self.bits)
            c,s = c+pad,s+pad
        return c.clip(-self.S,self.S),s.clip(-self.S,self.S)


@lru_cache(maxsize=16)
def arithmetic(bits):
    return Arithmetic(bits)


def domain(prior,ctx):
    dec = prior=="december"
    r = Q(ctx.rad.h,ctx.S)
    t = Q(ctx.beam[prior].h,ctx.S)
    return ((Q(-7,2),Q(7,2)),)*3+((Q(0) if dec else -r,r),)*3+(
        ((Q(-1,2),Q(1,2)),)*3 if dec else ((Q(-1,20),Q(1,20)),)*3
    )+(((Q(1),Q(31,20)),)*3 if dec else ((Q(13,10),Q(9,5)),)*3)+(
        (Q(20 if dec else 50),Q(200)), (Q(1,2) if dec else Q(2),Q(15)),
        (-t,t),(-t,t),(Q(-5),Q(5)),(Q(-5),Q(5)))


def in_prior(x,prior,ctx):
    return (len(x)==18 and all(a<=v<=b for v,(a,b) in zip(x,domain(prior,ctx)))
            and max(map(abs,x[3:6]))*ctx.S<=ctx.rad.l
            and max(map(abs,x[14:16]))*ctx.S<=ctx.beam[prior].l)


class Rays:
    """Initial state and all invariant optical factors for a hardware box."""
    def __init__(self,box,prior,ctx):
        self.ctx = ctx
        self.dec = prior=="december"
        p = [ctx.iv(*pair) for pair in box]
        tx,ty = p[14:16]
        z = (1+tx.sq()+ty.sq()).root().inv()
        self.initial = p[16]+6*tx,p[17]+6*ty,tx*z,ty*z
        self.motors = tuple((v[0],v[1],a[0],a[1]) for v,a in zip(box[:3],box[6:9]))
        self.stages = []
        for j,(r,n) in enumerate(zip(p[3:6],p[9:12])):
            n2=n.sq()
            self.stages.append((r,n2,n2-1,(1+r.sq())*(n2-1),
                                p[12 if j==2 else 13],ctx.kmax[j]*(n-1)))
        self.cache = {}

    def orientations(self,lo,hi):
        for vl,vh,pl,ph in self.motors:
            if lo==hi and vl==vh and pl==ph:
                t=vl*lo+pl
                yield self.rot(t)
            else:
                vals=(vl*lo,vh*lo,vl*hi,vh*hi)
                a,b = min(vals)+pl,max(vals)+ph
                yield self.ctx.rotation((a+b)/2,(b-a)/2)

    def rot(self,t):
        if t not in self.cache:
            if len(self.cache)>4096:
                self.cache.clear()
            self.cache[t] = self.ctx.rotation(t)
        return self.cache[t]

    def trace(self,orientations,*,strict=False):
        """Enclose all strictly valid rays. Strict mode certifies every ray."""
        x,y,qx,qy = self.initial
        ctx=self.ctx
        for j,(r,n2,contrast,critical,gap,kcap) in enumerate(self.stages):
            c,s = next(orientations)
            u,v = r*c,r*s
            h2 = n2-qx.sq()-qy.sq()
            h = h2.root()
            inc = h-u*qx-v*qy
            disc = inc.sq()-critical
            if min(h2.h,inc.h,disc.h)<=0:
                raise Impossible
            kick = contrast/(inc+disc.root())
            if self.dec and not strict:
                # December angular bounds, see ../check_transfer.py. No
                # clipping in the independent strict witness calculation.
                kick=kick.clip(0,kcap.h)
            z = h-kick
            height = 3+u*x+v*y
            if min(z.h,height.h)<=0:
                raise Impossible
            glass=height/inc
            ex,ey=x+glass*qx,y+glass*qy
            air=gap-u*ex-v*ey
            if air.h<=0:
                raise Impossible
            if strict and min(h2.l,inc.l,disc.l,z.l,height.l,air.l)<=0:
                raise Wide
            qx,qy=qx+kick*u,qy+kick*v
            if self.dec and not strict:
                z=z.clip(ctx.zmin[j],ctx.S)
                q=ctx.qmax[j]
                qx,qy=qx.clip(-q,q),qy.clip(-q,q)
            flight=air/z
            x,y=ex+flight*qx,ey+flight*qy
        return x,y
