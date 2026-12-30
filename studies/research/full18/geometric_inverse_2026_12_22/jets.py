"""Clock-free exact Snell graph jets and an existential polynomial compiler.

graph(settings, order, axis=0) returns an anchor, its directional derivative
and Taylor coefficients of the dependent screen coordinate, starting at
degree one. Inputs use face-vector components a1,b1,... and projective rates
w1,... in radians per common unit. See jets.md for gauges and scope.

compile_graph(coefficients, count) emits QF_NRA for rational graph
coefficients, including all physical placements, with registration free.
The first coefficient is slope. The second is half the second derivative.
No starting phase labels, exposure times, or clock fit are used.
"""
from fractions import Fraction as Q
from math import isqrt, sqrt
import argparse
import json
from pathlib import Path


PARAMETERS = ("tx","ty","bx","by","g","d") + tuple(
    s+str(i) for i in range(1,4) for s in ("a","b","n","w")
)


def _unsigned(value):
    # Avoid dependence on the interpreter's limit on decimal conversion.
    chunks = []
    while value >= 10**900:
        value,low = divmod(value,10**900)
        chunks.append(f"{low:0900}")
    return str(value)+"".join(reversed(chunks))


def _expr(x):
    if isinstance(x,_Real):
        return x.name
    x = Q(x)
    num = _unsigned(abs(x.numerator))
    if x.denominator!=1:
        num = f"(/ {num} {_unsigned(x.denominator)})"
    return f"(- {num})" if x<0 else num


class _Real:
    def __init__(self, owner, name):
        self.owner, self.name = owner, name

    def __add__(self,x):
        return self.owner.defn(f"(+ {self.name} {_expr(x)})")

    def __mul__(self,x):
        return self.owner.defn(f"(* {self.name} {_expr(x)})")

    def __neg__(self):
        return self.owner.defn(f"(- {self.name})")

    def __sub__(self,x):
        return self+(-x)

    def __rsub__(self,x):
        return (-self)+x

    __radd__ = __add__
    __rmul__ = __mul__

    def __truediv__(self,x):
        return self.owner.div(self,x)

    def __rtruediv__(self,x):
        return self.owner.div(x,self)


class _NRA:
    def __init__(self):
        self.lines = ["(set-logic QF_NRA)"]
        self.counter = 0

    def variable(self,name=None):
        if name is None:
            self.counter += 1
            name = f"z_{self.counter}"
        self.lines.append(f"(declare-const {name} Real)")
        return _Real(self,name)

    def test(self,body):
        self.lines.append(f"(assert {body})")

    def defn(self,body):
        z = self.variable()
        self.test(f"(= {z.name} {body})")
        return z

    def div(self,a,b):
        z = self.variable()
        self.test(f"(not (= {_expr(b)} 0))")
        self.test(f"(= (* {z.name} {_expr(b)}) {_expr(a)})")
        return z


def _positive(x):
    if isinstance(x,_Real):
        x.owner.test(f"(> {x.name} 0)")
    elif not x>0:
        raise ValueError("nonpositive physical guard at the anchor")


def _root(x):
    if isinstance(x,_Real):
        z = x.owner.variable()
        x.owner.test(f"(= (* {z.name} {z.name}) {x.name})")
        _positive(z)
        return z
    _positive(x)
    if isinstance(x,Q):
        z = Q(isqrt(x.numerator),isqrt(x.denominator))
        if z*z!=x:
            raise ValueError("irrational anchor radical, use float inputs or compile_graph")
        return z
    return sqrt(x)


def _conv(a,b,i):
    return sum(x*y for x,y in zip(a,b[i::-1]))


class _Series:
    """Truncated ordinary power series over rationals, floats or SMT variables."""
    def __init__(self,c):
        self.c = tuple(c)

    def __add__(self,x):
        if isinstance(x,_Series):
            return _Series(a+b for a,b in zip(self.c,x.c))
        return _Series((self.c[0]+x,)+self.c[1:])

    def __neg__(self):
        return _Series(-a for a in self.c)

    def __sub__(self,x):
        return self+(-x)

    def __mul__(self,x):
        if isinstance(x,_Series):
            return _Series(_conv(self.c,x.c,i) for i in range(len(self.c)))
        return _Series(a*x for a in self.c)

    def __truediv__(self,x):
        v = []
        for i,t in enumerate(self.c):
            v.append((t-sum(a*b for a,b in zip(v,x.c[i:0:-1])))/x.c[0])
        return _Series(v)

    def root(self):
        v = [_root(self.c[0])]
        for t in self.c[1:]:
            v.append((t-sum(a*b for a,b in zip(v[1:],reversed(v))))/(2*v[0]))
        return _Series(v)


def _rays(p,m):
    # Coefficients of the Lie derivative exp(sD) with formal indeterminate s.
    # No values of s are fitted or sampled.
    def constant(x):
        return _Series((x,)+(0,)*m)
    tx,ty = p["tx"],p["ty"]
    z = _root(1+tx*tx+ty*ty)
    q,r = constant(tx/z),constant(ty/z)
    x,y = constant(p["bx"]+6*tx),constant(p["by"]+6*ty)
    for i in range(1,4):
        tag = str(i)
        a,b = [p["a"+tag]],[p["b"+tag]]
        n,w = p["n"+tag],p["w"+tag]
        sq = a[0]*a[0]+b[0]*b[0]
        for j in range(1,m+1):
            a.append(-b[-1]*w/j)
            b.append(a[-2]*w/j)
        a,b = _Series(a),_Series(b)
        h = (constant(n*n)-q*q-r*r).root()
        inc = h-a*q-b*r
        _positive(inc.c[0])
        S = (inc*inc-(1+sq)*(n*n-1)).root()
        k = constant(n*n-1)/(inc+S)
        L = (a*x+b*y+3)/inc
        _positive(L.c[0])
        x,y = x+L*q,y+L*r
        q,r = q+k*a,r+k*b
        axial = h-k
        _positive(axial.c[0])
        air = (constant(p["d" if i==3 else "g"])-a*x-b*y)/axial
        _positive(air.c[0])
        x,y = x+air*q,y+air*r
    return x,y


def _power_columns(u,m):
    d = _Series((0,)+u.c[1:])
    power = d
    for i in range(m):
        yield power.c
        if i+1<m:
            power = power*d


def _chart(p,m,axis):
    if not isinstance(m,int) or m<1 or axis not in (0,1):
        raise ValueError("positive jet order and axis 0 or 1 required")
    pair = _rays(p,m)
    return pair[axis],pair[1-axis]


def graph(settings,order,axis=0,*,exact=True):
    """Evaluate a physically traversable anchor. The user supplies the prior.

    Defaults to exact rational arithmetic with rational square roots.
    Use exact=False for approximate floating values. Camera shifts are omitted.
    The anchor is in the requested (independent, dependent) chart order.
    """
    cast = Q if exact else float
    p = {key:cast(settings.get(key,0)) for key in PARAMETERS}
    u,v = _chart(p,order,axis)
    if u.c[1]==0:
        raise ValueError("singular graph projection")
    powers = []
    coefficients = []
    for i,col in enumerate(_power_columns(u,order),1):
        residual = v.c[i]-sum(c*s[i] for c,s in zip(coefficients,powers))
        coefficients.append(residual/col[i])
        powers.append(col)
    return (u.c[0],v.c[0]),u.c[1],tuple(coefficients)


def _prior(builder,p,count):
    test = builder.test
    for key,lo,hi in (("bx",-5,5),("by",-5,5),("g",Q(1,2),15),("d",20,200)):
        test(f"(and (<= {_expr(lo)} {key}) (<= {key} {hi}))")
    for key in ("tx","ty"):
        test(f"(and (<= (- (/ 1 25)) {key}) (<= {key} (/ 1 25)))")
        # Re(1+it)^45 >= 0 in this small interval iff |t|<=tan(2 degrees).
        t = p[key]
        b = 1+t*t
        h,k = 1,1
        for _ in range(2,46):
            h,k = k,2*k-b*h
        test(f"(>= {_expr(k)} 0)")
    flags = []
    for i in range(1,4):
        a,b,n,w = [p[key+str(i)] for key in ("a","b","n","w")]
        test(f"(and (<= 1 {n.name}) (<= {n.name} (/ 31 20)))")
        sq = a*a+b*b
        # tan^2(18 degrees)=1-2/sqrt(5).
        z = 1-sq
        test(f"(and (> {z.name} 0) (>= {_expr(5*z*z)} 4))")
        test(f"(=> (> {sq.name} 0) (> {n.name} 1))")
        test(f"(=> (= {sq.name} 0) (= {w.name} 0))")
        flags.append(f"(ite (> {sq.name} 0) 1 0)")
    test(f"(= (+ {' '.join(flags)}) {count})")


def compile_graph(coefficients,count,axis=0,*,fixed=None,model=False):
    """Exact finite graph-jet compatibility at a regular projection.

    Coefficients omit the constant term because registration is free.
    Optional fixed entries constrain chart variables, so w is already
    normalized to directional derivative of the chosen coordinate equal to 1.
    """
    c = tuple(map(Q,coefficients))
    if type(count)!=int or count not in (1,2,3):
        raise ValueError("active count must be 1, 2 or 3")
    b = _NRA()
    p = {key:b.variable(key) for key in PARAMETERS}
    _prior(b,p,count)
    if fixed is not None:
        for key,value in fixed.items():
            if key not in p:
                raise ValueError(f"unknown setting {key}")
            b.test(f"(= {key} {_expr(value)})")
    u,v = _chart(p,len(c),axis)
    b.test(f"(= {_expr(u.c[1])} 1)")
    powers = list(_power_columns(u,len(c)))
    for j in range(1,len(c)+1):
        rhs = sum(col[j]*coef for col,coef in zip(powers[:j],c[:j]))
        b.test(f"(= {_expr(v.c[j])} {_expr(rhs)})")
    b.lines.append("(check-sat)")
    if model:
        b.lines.append("(get-value ("+" ".join(PARAMETERS)+"))")
    return "\n".join(b.lines)+"\n"


if __name__=="__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("coefficients",type=Path,help="JSON list starting with the slope")
    ap.add_argument("--count",type=int,choices=(1,2,3),required=True)
    ap.add_argument("--axis",type=int,choices=(0,1),default=0)
    ap.add_argument("--model",action="store_true")
    opts = ap.parse_args()
    data = json.loads(opts.coefficients.read_text(encoding="utf-8"),parse_float=Q)
    print(compile_graph(data,opts.count,opts.axis,model=opts.model),end="")
