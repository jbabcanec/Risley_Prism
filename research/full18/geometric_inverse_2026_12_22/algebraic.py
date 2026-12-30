"""Exact global inverse for an implicit algebraic drawing in unit-circle charts.

Input polynomial is a list of [x power, y power, rational coefficient].
The target consists of P=0 and all optional closed clips Q_j>=0. A
nonzero P must be supplied. See algebraic.md for the two queries below.
No grid, time variables, or supplied motor directions are used.
"""
from fractions import Fraction as Q
from itertools import combinations
from math import comb
from research.full18.window_inverse_2026_12_22 import equations as E
from . import rank_two,rank_three


def limits(slots,d):
    """Return (weight of position numerator, algebra rank, resonance height)."""
    if type(d)!=int or d<1 or not slots or tuple(slots)!=tuple(sorted(set(slots))) or not set(slots)<={1,2,3}:
        raise ValueError("choose increasing active positions in 1..3 and positive degree")
    w=H=0
    rank=1
    for i in (1,2,3):
        if w:
            rank*=2
        if i in slots:
            rank*=2
            w+=2
        H+=2*w
    return H,rank,2*H*rank*d


def plan(k,d):
    if type(k)!=int or k not in (1,2,3):
        raise ValueError("count ceiling in 1..3")
    R=max(limits(s,d)[2] for s in combinations((1,2,3),k))
    if k>=2:
        rank_two.check()
    if k==3:
        rank_three.check()
    return dict(at_most=k,degree=d,resonance=R,bound=R**(k-1),exception_query=k==3)


def _polynomial(terms):
    a={}
    for i,j,c in terms:
        if type(i)!=int or type(j)!=int or min(i,j)<0:
            raise ValueError("expected nonnegative integer exponents")
        a[i,j]=a.get((i,j),Q(0))+E.number(c)
    return {k:c for k,c in a.items() if c}


def _eval(a,x,y):
    def term(i,j,c):
        return E._many("*",[E.lit(c)]+[x]*i+[y]*j)
    return E._many("+",[term(i,j,c) for (i,j),c in a.items()]) if a else "0"


def _hardware(k,all_three=False):
    g=E._Graph()
    g.interval("screen",20,200)
    g.interval("gap",Q(1,2),15)
    for t in ("tx","ty"):
        g.var(t)
        g.rules.append(E._beam(t))
    for b in ("bx","by"):
        g.interval(b,-5,5)
    g.pair("shift")
    initial=[]
    for i in range(1,4):
        initial.append(g.pair(f"home{i}"))
        r=g.interval(f"slope2_{i}",0,1)
        g.rules.extend([f"(= {r} {E._norm(*initial[-1])})",f"(>= (* 5 {E._square(f'(- 1 {r})')}) 4)"])
        n=g.interval(f"n{i}",1,Q(31,20))
        g.rules.append(f"(=> (= {n} 1) (= {r} 0))")
    count="(+ "+" ".join(f"(ite (> slope2_{i} 0) 1 0)" for i in range(1,4))+")"
    g.rules.extend([f"(>= {count} {3 if all_three else 1})",f"(<= {count} {k})"])
    return g,initial


def _head(g,P,clips):
    test=[f"(= {_eval(P,'x','y')} 0)"]+[f"(>= {_eval(q,'x','y')} 0)" for q in clips]
    return ["(set-logic NRA)",
            "(define-fun drawing ((x Real) (y Real)) Bool "+E._many("and",test)+")",
            *(f"(declare-fun {n} () Real)" for n in g.variables),
            *(f"(declare-fun {n} () Bool)" for n in g.booleans),
            *(f"(assert {rule})" for rule in g.rules)]


def _bind(names):
    return " ".join(f"({v} Real)" for v in names)


def _predicate(title,args,local,extra):
    return (f"(define-fun {title} ({_bind(args)}) Bool\n"
            f" (exists ({_bind(local.variables)})\n  (and "+
            "\n       ".join(local.rules+extra)+")))")


def _arc(P,clips,spec):
    glob,a=_hardware(spec["at_most"])
    glob.interval("cut",-1,1)
    phase=["c","s"]
    loc=E._Graph()
    slopes=E._unknown_direction(glob,loc,a,phase,dict(bound=spec["bound"],bits=spec["bound"].bit_length()))
    x,y=E._spot(loc,slopes)
    out=_head(glob,P,clips)
    out.extend([
        "(define-fun window ((c Real) (s Real)) Bool (and (= (+ (* c c) (* s s)) 1) (>= c cut)))",
        _predicate("ray",phase+["u","v"],loc,[f"(= u {x})",f"(= v {y})"]),
        "(assert (forall ((c Real) (s Real)) (=> (window c s) "
        "(exists ((u Real) (v Real)) (and (ray c s u v) (drawing u v))))))",
        "(assert (forall ((u Real) (v Real)) (=> (drawing u v) "
        "(exists ((c Real) (s Real)) (and (window c s) (ray c s u v))))))",
        "(check-sat)"])
    return "\n".join(out)+"\n"


class _Analytic(E._Graph):
    def positive(self,name,expr=None):
        # Only the analytic continuation can use nonpositive flight lengths.
        if name.startswith(("glass","air")):
            return self.var(name,expr)
        return super().positive(name,expr)


def _plane(P,clips,spec):
    glob,a=_hardware(3,True)
    loc=_Analytic()
    # Home is an actual strictly traversed point on the drawing.
    sx,sy=E._spot(glob,a)
    glob.rules.append(f"(drawing {sx} {sy})")
    args=[]
    product=("1","0")
    nonzero=[]
    slopes=[]
    for i,home in enumerate(a,1):
        z=[f"c{i}",f"s{i}"]
        args+=z
        slopes.append(E._mul(*home,*z))
        negative=glob.switch(f"negative{i}")
        bits=spec["resonance"].bit_length()
        digits=[glob.switch(f"pick{i}_{j}") for j in range(bits)]
        nonzero+=digits
        val=E._many("+",(f"(ite {b} {2**j} 0)" for j,b in enumerate(digits)))
        glob.rules.append(f"(<= {val} {spec['resonance']})")
        for j,(bit,(x,y)) in enumerate(zip(digits,loc.powers(f"p{i}",z,bits))):
            prod=E._mul(*product,x,f"(ite {negative} (- {y}) {y})")
            product=loc.pair(f"acc{i}_{j}",[f"(ite {bit} {v} {u})" for v,u in zip(prod,product)])
    glob.rules.append(E._many("or",nonzero))
    x,y=E._spot(loc,slopes)
    guard=E._many("and",[f"(= {E._norm(*args[2*i:2*i+2])} 1)" for i in range(3)])
    same=f"(and (= {product[0]} 1) (= {product[1]} 0))"
    out=_head(glob,P,clips)
    out.extend([_predicate("planeTest",args,loc,[f"(=> {same} (= {_eval(P,x,y)} 0))"]),
                f"(assert (forall ({_bind(args)}) (=> {guard} (planeTest {' '.join(args)}))))",
                "(check-sat)"])
    return "\n".join(out)+"\n"


def compile_smt(polynomial,clips=(),at_most=3,*,exception=False):
    P=_polynomial(polynomial)
    d=max((i+j for i,j in P),default=0)
    if not d:
        raise ValueError("nonconstant polynomial required")
    spec=plan(at_most,d)
    clips=[_polynomial(q) for q in clips]
    if exception and at_most!=3:
        raise ValueError("only three-active has an exceptional plane query")
    return (_plane if exception else _arc)(P,clips,spec)
