"""Exact rank certificates for geometric graph derivatives of the coupled Snell map.

Fractions certify physical inequalities at the anchor. Polynomial and dual
Taylor arithmetic reduced modulo one prime proves a nonzero real minor. No
exposure times and no finite differences are used. See jets.md.
"""
from fractions import Fraction as Q
from itertools import combinations
from math import isqrt

P = 1000003
ORDER = 18


def _field(x):
    return x.numerator * pow(x.denominator, -1, P) % P


def _check(test, label):
    if not test:
        raise ArithmeticError(label)


def _stereo(u, v):
    u, v = Q(u), Q(v)
    den = 1+u*u+v*v
    return 2*u/den, 2*v/den, 2/den-1


def witness(slots):
    """One rational construction for every subset of physical slots (1-based)."""
    slots = tuple(slots)
    if not slots or slots != tuple(sorted(set(slots))) or not set(slots) <= {1,2,3}:
        raise ValueError("use an increasing nonempty subset of (1,2,3)")
    q, w, z = _stereo("1/140", "-1/220")
    tx, ty = q/z, w/z
    _check(q*q+w*w+z*z == 1 and z>0 and max(abs(tx),abs(ty))<Q(3,100), "beam")
    config = dict(tx=tx, ty=ty, bx=Q(4,7), by=Q(-2,9), g=Q(9),
                  d=Q(110), cx=Q(0), cy=Q(0))
    x, y = config["bx"]+6*tx, config["by"]+6*ty
    roots = [z]
    aims = [("1/40","1/50"),("-1/60","1/30"),("1/50","-1/45")]
    for j in range(1,4):
        t = Q(29+j,10) - Q(1,5)
        n,h = (t+(q*q+w*w)/t)/2, (t-(q*q+w*w)/t)/2
        config["n"+str(j)] = n
        _check(h*h+q*q+w*w==n*n and h>0 and 1<n<Q(31,20), "positive glass root")
        r, s, Z = _stereo(*aims[j-1]) if j in slots else (q,w,z)
        k = h-Z
        a, b = (r-q)/k, (s-w)/k
        if j in slots:
            _check(0<a*a+b*b<Q(3,10)**2,"wedge tangent")
            config["a"+str(j)] = a
            config["b"+str(j)] = b
            config["w"+str(j)] = Q([5,-7,11][j-1],11)
        inc = h-a*q-b*w
        S = inc-(1+a*a+b*b)*k
        _check(inc>0 and S>0 and k>0 and Z>0 and
               S*S==inc*inc-(1+a*a+b*b)*(n*n-1),"positive exit root")
        length = (3+a*x+b*y)/inc
        x += length*q
        y += length*w
        air = (config["d" if j==3 else "g"]-a*x-b*y)/Z
        _check(length>0 and air>0, "forward travel")
        x += air*r
        y += air*s
        q,w,z = r,s,Z
        roots += [h,S]
    return config, roots, (x,y)


def _sum(a,b):
    return tuple((x+y)%P for x,y in zip(a,b))


def _mul(a,b):
    return tuple(sum(x*y for x,y in zip(a,b[i::-1]))%P for i in range(len(b)))


def _scale(a,m):
    return tuple(m*x%P for x in a)


def _derivative(a):
    return tuple(i*x%P for i,x in enumerate(a) if i)+(0,)


def _inv(a):
    c = pow(a[0],-1,P)
    b = [c]
    for i in range(1,len(a)):
        b.append(-c*sum(x*y for x,y in zip(a[1:],reversed(b)))%P)
    return tuple(b)


def _sqrt(a,b0):
    _check(b0*b0%P == a[0], "radical mismatch")
    c = pow(2*b0,-1,P)
    b = [b0]
    for x in a[1:]:
        b.append(c*(x-sum(r*s for r,s in zip(b[1:],reversed(b))))%P)
    return tuple(b)


class _Jet:
    """A truncated Taylor series and one series per active derivative column."""
    def __init__(self, v, d):
        self.v, self.d = v, d

    def __add__(self, other):
        if isinstance(other,int):
            return _Jet(((self.v[0]+other)%P,)+self.v[1:], self.d)
        d = self.d.copy()
        for key,value in other.d.items():
            d[key] = _sum(d[key],value) if key in d else value
        return _Jet(_sum(self.v,other.v), d)

    __radd__ = __add__

    def __neg__(self):
        return self*(-1)

    def __sub__(self,other):
        return self+(-other)

    def __mul__(self, other):
        if isinstance(other,int):
            return _Jet(_scale(self.v,other), {k:_scale(a,other) for k,a in self.d.items()})
        d = {k:_mul(a,other.v) for k,a in self.d.items()}
        for k,a in other.d.items():
            z = _mul(a,self.v)
            d[k] = _sum(d[k],z) if k in d else z
        return _Jet(_mul(self.v,other.v), d)

    __rmul__ = __mul__

    def scaled_tangent(self,v,factor):
        return _Jet(v,{k:_mul(a,factor) for k,a in self.d.items()})

    def root(self,constant):
        b = _sqrt(self.v,_field(constant))
        return self.scaled_tangent(b,_inv(_scale(b,2)))

    def __truediv__(self,other):
        b = _inv(other.v)
        return self*other.scaled_tangent(b,_scale(_mul(b,b),-1))


def normal_matrix(slots,order=ORDER):
    """Rows are orders 0..order-1 of X'δY−Y'δX in an analytic local chart."""
    if not isinstance(order,int) or not 1<=order<P:
        raise ValueError("invalid differentiation order")
    config,roots,anchor = witness(slots)
    zero = (0,)*(order+1)
    one = (1,)+zero[1:]

    def var(name):
        return _Jet(_scale(one,_field(config[name])),{name:one})

    tx,ty = var("tx"),var("ty")
    den = (1+tx*tx+ty*ty).root(1/roots[0])
    q,w = tx/den,ty/den
    x,y = var("bx")+6*tx,var("by")+6*ty
    for j in range(1,4):
        tag = str(j)
        n = var("n"+tag)
        if j in slots:
            rate = _field(config["w"+tag])
            c,s = [1],[0]
            for i in range(1,order+1):
                m = rate*pow(i,-1,P)%P
                c.append(-m*s[-1]%P)
                s.append(m*c[-2]%P)
            a,b = var("a"+tag),var("b"+tag)
            c,s = _Jet(tuple(c),{}),_Jet(tuple(s),{})
            a,b = a*c-b*s, b*c+a*s
            a.d["w"+tag] = (0,)+_scale(b.v[:-1],-1)
            b.d["w"+tag] = (0,)+a.v[:-1]
        else:
            a,b = _Jet(zero,{}),_Jet(zero,{})
        h = (n*n-q*q-w*w).root(roots[2*j-1])
        inc = h-a*q-b*w
        S = (inc*inc-(1+a*a+b*b)*(n*n-1)).root(roots[2*j])
        k = (n*n-1)/(inc+S)
        length = (3+a*x+b*y)/inc
        x,y = x+length*q,y+length*w
        q,w = q+k*a,w+k*b
        air = (var("d" if j==3 else "g")-a*x-b*y)/(h-k)
        x,y = x+air*q,y+air*w
    x,y = x+var("cx"),y+var("cy")
    _check((x.v[0],y.v[0])==tuple(map(_field,anchor)),"anchor mismatch")
    _check(x.v[1]!=0,"singular graph chart")
    u,v = _derivative(x.v),_derivative(y.v)
    cols = [_sum(_mul(y.d.get(key,zero),u), _scale(_mul(x.d.get(key,zero),v),-1))[:-1]
            for key in config]
    return tuple(config), list(zip(*cols))


def _minor(cols,matrix):
    a = list(map(list,matrix))
    pivots = []
    det = 1
    rank = 0
    for j,key in enumerate(cols):
        i = next((i for i in range(rank,len(a)) if a[i][j]),None)
        if i is None:
            continue
        if i!=rank:
            a[i],a[rank] = a[rank],a[i]
            det = -det
        t = a[rank][j]
        det = det*t%P
        pivots.append(key)
        inv = pow(t,-1,P)
        for i in range(rank+1,len(a)):
            m = a[i][j]*inv%P
            a[i] = [(x-m*y)%P for x,y in zip(a[i],a[rank])]
        rank += 1
    _check(rank==len(matrix),"requested leading-row minor is singular")
    return pivots,det


def report():
    _check(P>2 and all(P%i for i in range(2,isqrt(P)+1)),"coefficient modulus")
    for k in range(1,4):
        for slots in combinations((1,2,3),k):
            names,matrix = normal_matrix(slots)
            for r in range(ORDER,0,-1):
                try:
                    pivots,det = _minor(names,matrix[:r])
                except ArithmeticError:
                    continue
                yield slots,r,det,tuple(name for name in names if name not in pivots)
                break


if __name__=="__main__":
    for row in report():
        print(*row)
