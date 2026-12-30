"""Compile the unordered inverse to a compact first-order real formula.

No angular grids are listed. Shared powers and quantified binary indices
represent the entire gap test. With a fixed integer rate direction the
continuous arc is represented exactly, at zero extra error. An integer
direction_bound covers every signed direction in a box in one continuous
formula. The value "auto" uses the integer direction theorem in compiler.md.
"""
from fractions import Fraction as Q
from math import ceil,comb
import argparse
from pathlib import Path
from . import arc,translation
from research.full18.realizability_2026_12_22.engine.problem import number,read_json


def integer_bound(d,delta):
    """Height of an integer direction approximating an arbitrary torus arc."""
    delta=number(delta)
    if type(d)!=int or d not in (1,2,3) or not 0<delta<=1:
        raise ValueError("expected 1 to 3 motors and 0 < delta <= 1")
    return ceil(45*(24/delta)**(d-1))


def _integer_center(u,basis,metric,q2,K):
    """Nearest planes in the initial ellipsoid. Return z and a scale b."""
    g,_,_=arc.gram(basis,metric)
    B=arc._ceil_root(1/q2)
    target=arc.mul(u,B)
    z=(Q(0),)*len(u)
    for v,c in zip(g,arc.dual(basis)):
        n=round(arc.dot(v,arc.add(target,z,-1)))
        z=arc.add(z,c,n)
    r=arc.add(z,target,-1)
    b=B+arc.dot(u,r)/(arc.dot(u,u)+16/(K*K))
    r=arc.add(z,u,-b)
    if (b<=0 or not 1<=4*b*b*q2<=25 or
            (K*K*arc.dot(r,r)+16*(b-B)**2)*q2>4):
        raise ArithmeticError("ellipsoid rounding failed")
    return z,b


def _integer_lift(z,b,lattice,h2,K):
    """Preserve the slow projection, avoiding short resonances in the fiber."""
    if not lattice:
        return z
    primal=arc.reduce_basis(lattice)
    value=arc._ceil_root(144*b*b*h2)
    y=z
    for v,l in zip(primal,arc.dual(primal)):
        old=arc.dot(l,z)
        shift=ceil(value-old)
        y=arc.add(y,v,shift)
        value+=(old+shift)*arc._floor_root(K*K*arc.dot(v,v))
    return y


def rational_direction(turns,delta):
    """Compress to a partial integer orbit, with no prescribed duration.

    For rational u the output m and b satisfy H(A(u), A(m/b)) <= delta.
    The signed integer direction is *shared* over the entire window.
    No screen measurements are used in this step.
    """
    u=tuple(map(number,turns))
    delta=number(delta)
    cap=integer_bound(len(u),delta)
    eps=delta/2
    K=4/eps
    lattice=arc.identity(len(u))
    w=(Q(0),)*len(u)
    cuts=[]
    while lattice:
        a=arc.add(u,w,-1)
        h2=max(Q(1),4*arc.dot(w,w)/(eps*eps))
        def metric(x,y):
            return arc.dot(x,y)/(K*K)+arc.dot(x,a)*arc.dot(y,a)/(16*h2)
        basis=arc.reduce_basis(arc.dual(lattice),metric)
        l=basis[0]
        size=metric(l,l)
        if not cuts:
            q2=min(Q(1),size)
            z,b=_integer_center(u,basis,metric,q2,K)
        if size>1:
            break
        w=arc.add(w,l,arc.dot(a,l)/arc.dot(l,l))
        lattice=arc.dual(basis)[1:]
        cuts.append(arc._text(l))
    y=_integer_lift(z,b,lattice,h2,K)
    if any(t.denominator!=1 for t in y) or arc.dot(y,y)>cap*cap:
        raise ArithmeticError("integer direction exceeds height bound")
    return dict(kind="integer_direction_v1",turns=arc._text(u),delta=str(delta),
                cap=cap,direction=list(map(int,y)),denominator=str(b),
                initial_quality_squared=str(q2),center=arc._text(z),
                cuts=cuts,fast_dimension=len(lattice),slow_projection=arc._text(w))


def lit(x):
    x=Q(x)
    if x<0:
        return f"(- {lit(-x)})"
    if x.denominator==1:
        return str(x.numerator)
    return f"(/ {x.numerator} {x.denominator})"


def _many(op,xs):
    xs=list(xs)
    if not xs:
        return "true" if op=="and" else "false"
    if len(xs)==1:
        return xs[0]
    return "("+op+" "+" ".join(xs)+")"


def _square(z):
    return f"(* {z} {z})"


def _norm(x,y):
    return f"(+ {_square(x)} {_square(y)})"


def _dot(a,b,c,d):
    return f"(+ (* {a} {c}) (* {b} {d}))"


def _mul(x,y,c,s):
    return f"(- (* {x} {c}) (* {y} {s}))",f"(+ (* {x} {s}) (* {y} {c}))"


def _beam(t):
    # Re(1+i*t)^45 >= 0 inside [-.04,.04] selects |t|<=tan(2 degrees).
    poly=lit(comb(45,44))
    for j in reversed(range(22)):
        poly=f"(+ {lit((-1)**j*comb(45,2*j))} (* {_square(t)} {poly}))"
    return f"(and (<= {_square(t)} (/ 1 625)) (>= {poly} 0))"


class _Graph:
    def __init__(self):
        self.variables=[]
        self.booleans=[]
        self.rules=[]

    def switch(self,name):
        self.booleans.append(name)
        return name

    def var(self,name,expr=None):
        self.variables.append(name)
        if expr is not None:
            self.rules.append(f"(= {name} {expr})")
        return name

    def pair(self,name,expr=(None,None)):
        return tuple(self.var(name+c,z) for c,z in zip("xy",expr))

    def positive(self,name,expr=None):
        self.var(name,expr)
        self.rules.append(f"(> {name} 0)")
        return name

    def interval(self,name,lo,hi):
        self.var(name)
        self.rules.append(f"(and (<= {lit(lo)} {name}) (<= {name} {lit(hi)}))")
        return name

    def powers(self,label,z,size):
        b=[z]
        for j in range(1,size):
            b.append(self.pair(f"{label}_{j}",_mul(*b[-1],*b[-1])))
        return b


def _spot(g,slopes,failures=None):
    # A real ray has a unique continuation through each passing guard.
    # A fixed-scanner counterexample checks the *first* failed guard
    # before requiring any undefined square root or division.
    def guard(expression):
        if failures is not None:
            failures.append((len(g.rules),f"(<= {expression} 0)"))

    z=g.positive("sourceZ")
    g.rules.append(f"(= (* {_square(z)} (+ 1 {_norm('tx','ty')})) 1)")
    x,y=g.pair("start",("(+ bx (* 6 tx))","(+ by (* 6 ty))"))
    q,w=g.pair("momentum",("(* tx sourceZ)","(* ty sourceZ)"))
    for i,(u,v) in enumerate(slopes,1):
        gap="gap" if i<3 else "screen"
        n2=_square(f"n{i}")
        guard(f"(- {n2} {_norm(q,w)})")
        h=g.positive(f"h{i}")
        g.rules.append(f"(= (+ {_square(h)} {_norm(q,w)}) {n2})")
        incidence=f"(- {h} {_dot(u,v,q,w)})"
        guard(incidence)
        inc=g.positive(f"inc{i}",incidence)
        disc=f"(- {_square(inc)} (* (+ 1 {_norm(u,v)}) (- {n2} 1)))"
        guard(disc)
        root=g.positive(f"root{i}")
        g.rules.append(f"(= {_square(root)} {disc})")
        k=g.var(f"kick{i}")
        g.rules.append(f"(= (* {k} (+ {inc} {root})) (- {n2} 1))")
        guard(f"(- {h} {k})")
        z=g.positive(f"z{i}",f"(- {h} {k})")
        guard(f"(+ 3 {_dot(u,v,x,y)})")
        glass=g.positive(f"glass{i}")
        g.rules.append(f"(= (* {glass} {inc}) (+ 3 {_dot(u,v,x,y)}))")
        a,b=g.pair(f"face{i}",(f"(+ {x} (* {glass} {q}))",f"(+ {y} (* {glass} {w}))"))
        guard(f"(- {gap} {_dot(u,v,a,b)})")
        air=g.positive(f"air{i}")
        g.rules.append(f"(= (* {z} {air}) (- {gap} {_dot(u,v,a,b)}))")
        q,w=g.pair(f"out{i}",(f"(+ {q} (* {k} {u}))",f"(+ {w} (* {k} {v}))"))
        x,y=g.pair(f"hit{i}",(f"(+ {a} (* {air} {q}))",f"(+ {b} (* {air} {w}))"))
    return "(+ shiftx "+x+")","(+ shifty "+y+")"


def plan(eps,eta,k,direction=None,*,direction_bound=None):
    e,g=number(eps),number(eta)
    if e<0 or g<0 or type(k)!=int or k not in (1,2,3):
        raise ValueError("bad tolerance or count")
    if direction_bound is not None:
        if direction is not None:
            raise ValueError("choose direction or direction_bound")
        if direction_bound=="auto":
            if k==1:
                return plan(e,g,k)
            if not g:
                raise ValueError("automatic height needs positive eta")
            rho=min(Q(1,100),g/20000)
            M=integer_bound(k,rho/7)
            return dict(mode="integer_gap",bound=M,bits=M.bit_length(),
                        nodes=None,rho=rho,allowance=e+g)
        if type(direction_bound)!=int or direction_bound<0:
            raise ValueError("expected nonnegative integer height or auto")
        return dict(mode="integer",bound=direction_bound,
                    bits=max(1,direction_bound.bit_length()),nodes=None,allowance=e)
    if direction is not None or k==1:
        d=tuple(direction) if direction is not None else (1,1,1)
        if len(d)!=3 or not all(type(v)==int for v in d):
            raise ValueError("direction needs three signed integers")
        return dict(mode="continuous",direction=d,nodes=None,allowance=e)
    if not g:
        raise ValueError("free directions with two or three slots need positive eta")
    rho=min(Q(1,100),g/40000)
    W=arc.bound(k,rho/14)
    bits=ceil(14*W/rho).bit_length()
    return dict(mode="gap",bits=bits,nodes=1<<bits,turn_bound=W,
                rho=rho,allowance=e+g/2)


def _unknown_direction(glob,loc,initial,args,spec):
    """Global signed digits select powers of a single quantified angle."""
    powers=loc.powers("phase",args,spec["bits"])
    slopes=[]
    for i,z in enumerate(initial,1):
        negative=glob.switch(f"negative{i}")
        digits=[glob.switch(f"pick{i}_{j}") for j in range(spec["bits"])]
        value=_many("+",(f"(ite {a} {1<<j} 0)" for j,a in enumerate(digits)))
        glob.rules.extend([f"(<= {value} {spec['bound']})",
                           f"(=> (= slope2_{i} 0) (= {value} 0))",
                           f"(=> (= {value} 0) (not {negative}))"])
        for j,(pick,(c,s)) in enumerate(zip(digits,powers)):
            product=_mul(*z,c,f"(ite {negative} (- {s}) {s})")
            z=loc.pair(f"turn{i}_{j}",[f"(ite {pick} {a} {b})" for a,b in zip(product,z)])
        slopes.append(z)
    return slopes


def _fixed_direction(loc,initial,args,d):
    powers=loc.powers("phase",args,max(abs(n) for n in d).bit_length())
    slopes=[]
    for i,(z,n) in enumerate(zip(initial,d),1):
        for j in range(abs(n).bit_length()):
            if (abs(n)>>j)&1:
                c,s=powers[j]
                z=loc.pair(f"turn{i}_{j}",_mul(*z,c,s if n>0 else f"(- {s})"))
        slopes.append(z)
    return slopes


def compile_smt(points,eps,eta,at_most=3,*,direction=None,direction_bound=None):
    p=translation._cloud(points)
    if not p:
        raise ValueError("empty image")
    spec=plan(eps,eta,at_most,direction,direction_bound=direction_bound)
    glob,loc=_Graph(),_Graph()
    glob.interval("screen",20,200)
    glob.interval("gap",Q(1,2),15)
    for t in ("tx","ty"):
        glob.var(t)
        glob.rules.append(_beam(t))
    for b in ("bx","by"):
        glob.interval(b,-5,5)
    glob.pair("shift")
    initial=[]
    for i in range(1,4):
        initial.append(glob.pair(f"home{i}"))
        r=glob.interval(f"slope2_{i}",0,1)
        glob.rules.extend([f"(= {r} {_norm(*initial[-1])})",f"(>= (* 5 {_square(f'(- 1 {r})')}) 4)"])
        n=glob.interval(f"n{i}",1,Q(31,20))
        glob.rules.append(f"(=> (= {n} 1) (= {r} 0))")
    count="(+ "+" ".join(f"(ite (> slope2_{i} 0) 1 0)" for i in range(1,4))+")"
    glob.rules.extend([f"(>= {count} 1)",f"(<= {count} {at_most})"])
    slopes=[]
    if spec["mode"]!="gap":
        glob.interval("cut",-1,1)
        args=["cosine","sine"]
        typ="Real"
        valid=f"(and (= {_norm(*args)} 1) (>= cosine cut))"
        if "bound" in spec:
            slopes=_unknown_direction(glob,loc,initial,args,spec)
        else:
            slopes=_fixed_direction(loc,initial,args,spec["direction"])
    else:
        bits=spec["bits"]
        args=[f"bit{j}" for j in range(bits)]
        typ="Bool"
        valid="true"
        for i,z in enumerate(initial,1):
            step=glob.pair(f"step{i}")
            glob.rules.extend([f"(= {_norm(*step)} 1)",
                               f"(>= {step[0]} {lit(1-spec['rho']**2/2)})"])
            for j,power in enumerate(glob.powers(f"power{i}",step,bits)):
                rotated=_mul(*z,*power)
                z=loc.pair(f"turn{i}_{j}",[f"(ite {args[j]} {a} {b})" for a,b in zip(rotated,z)])
            slopes.append(z)
    xy=_spot(loc,slopes)
    e2=lit(spec["allowance"]**2)
    def near(a,b):
        return f"(<= {_norm(f'(- {xy[0]} {a})',f'(- {xy[1]} {b})')} {e2})"
    cover=_many("or",(near(lit(x),lit(y)) for x,y in p))
    loc.rules.append(f"(ite forward {cover} {near('px','py')})")
    target=_many("or",(f"(and (= px {lit(x)}) (= py {lit(y)}))" for x,y in p))
    bind=" ".join(f"({z} {typ})" for z in args)
    names=" ".join(args)
    local=" ".join(f"({z} Real)" for z in loc.variables)
    out=["; Unordered coupled Snell inverse, mode "+spec["mode"],"(set-logic NRA)"]
    out.extend(f"(declare-fun {v} () Real)" for v in glob.variables)
    out.extend(f"(declare-fun {v} () Bool)" for v in glob.booleans)
    out.extend(f"(assert {r})" for r in glob.rules)
    out.extend([f"(define-fun matchSpot ({bind} (forward Bool) (px Real) (py Real)) Bool",
                f" (exists ({local}) (and",*["  "+r for r in loc.rules], " )))",
                f"(assert (forall ({bind}) (=> {valid} (matchSpot {names} true 0 0))))",
                f"(assert (forall ((px Real) (py Real)) (=> {target}",
                f" (exists ({bind}) (and {valid} (matchSpot {names} false px py))))))",
                "(check-sat)"])
    return "\n".join(out)+"\n"


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("points",type=Path)
    ap.add_argument("--eps",required=True)
    ap.add_argument("--eta",default="0")
    ap.add_argument("--at-most",type=int,choices=(1,2,3),required=True)
    group=ap.add_mutually_exclusive_group()
    group.add_argument("--direction",type=int,nargs=3)
    group.add_argument("--direction-bound",type=lambda s:s if s=="auto" else int(s),
                       help="integer height for exact arcs, or auto for a positive-gap direction cap")
    a=ap.parse_args()
    print(compile_smt(read_json(a.points,decimal=True),a.eps,a.eta,a.at_most,
                      direction=a.direction,direction_bound=a.direction_bound),end="")
