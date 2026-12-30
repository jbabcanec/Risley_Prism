"""Independent direction compression, graph substitution and local SMT checks."""
from decimal import Decimal as D,localcontext
from fractions import Fraction as Q
from itertools import permutations,product
from math import ceil
from random import Random
import re
import subprocess
import unittest
from unittest.mock import patch

from . import equations as eq,smt
from .test_arc import cells,inner,matrix


def add(x,y,k=1):
    return tuple(a+b*k for a,b in zip(x,y))


class IntegerArcs(unittest.TestCase):
    def check(self,u,delta):
        u=tuple(map(Q,u))
        d=len(u)
        e=delta/2
        K=4/e
        p=eq.rational_direction(u,delta)
        b=Q(p["denominator"])
        q2=Q(p["initial_quality_squared"])
        z=tuple(map(Q,p["center"]))
        y=tuple(map(Q,p["direction"]))
        self.assertLessEqual(inner(y,y),(45*(24/delta)**(d-1))**2)
        self.assertTrue(all(t.denominator==1 for t in y+z))
        self.assertTrue(1<=4*b*b*q2<=25)
        residual=add(z,u,-b)
        self.assertLessEqual(inner(residual,residual),(b*e)**2)
        # Recover the slow projections independently from orthogonal cuts.
        cuts=matrix(p["cuts"])
        w=wp=(Q(0),)*d
        D2=Q(1)
        for j,l in enumerate(cuts,1):
            self.assertTrue(all(inner(l,t)==0 for t in cuts[:j-1]))
            self.assertEqual(inner(l,z),inner(l,y))
            L=inner(l,l)
            w=add(w,l,inner(l,u)/L)
            wp=add(wp,l,inner(l,y)/L/b)
            D2*=L
            h2=max(Q(1),4*inner(w,w)/e**2)
            self.assertGreaterEqual(D2,1)
            self.assertLessEqual(h2*D2,q2*(12/e)**(2*j))
        self.assertEqual(tuple(map(Q,p["slow_projection"])),w)
        self.assertLessEqual(inner(add(w,wp,-1),add(w,wp,-1)),e**2)
        f=p["fast_dimension"]
        self.assertEqual(f,d-len(cuts))
        v=tuple(t/b for t in y)
        if not f:
            self.assertEqual(w,u)
            self.assertEqual(y,z)
        else:
            # Every dual vector is a projection of some integer vector.
            # Try all small lifts, independently of the chosen lattice basis.
            for a in product(range(-2,3),repeat=d):
                l=tuple(map(Q,a))
                for row in cuts:
                    l=add(l,row,-inner(l,row)/inner(row,row))
                if 0<inner(l,l)<=K*K:
                    self.assertGreaterEqual(inner(l,v)**2,16*max(1,4*inner(wp,wp)/e**2))
        return v,f

    def test_arithmetic_and_saturation(self):
        rng=Random(22122026)
        seen=set()
        for d in (1,2,3):
            self.check([0]*d,Q(1,7))
            for f in range(d+1):
                u=[10**(15*(i+1)) for i in range(f)]+[0]*(d-f)
                v,t=self.check(u,Q(1,8))
                seen.add((d,t))
                if not f:
                    self.assertEqual(v,(0,)*d)
                else:
                    self.assertTrue(all(x==0 for x in v[f:]))
            for e in (Q(1,2),Q(11,10**16)):
                self.check([Q(rng.randrange(-10**44,10**44),51) for _ in range(d)],e)
                u=[10**40,-2*10**40+Q(1,117),3*10**40-Q(7,13)]
                self.check(u[:d],e)
        self.assertEqual(len(seen),9)

    def test_continuous_coverage_in_both_directions(self):
        # Exact sample cells imply an independent Hausdorff bound by the
        # same bin argument as test_arc. This checks the integer replacement.
        for raw,delta in [((1,2,4),Q(1,4)),((31,-23),Q(1,3)),
                          ((100,200,300),Q(1,3)),((81,108,-11),Q(1,2)),
                          ((7,53,281),Q(1))]:
            v,_=self.check(raw,delta)
            a,b=cells(raw,delta),cells(v,delta)
            n=ceil(4/delta)
            offsets=list(product((-1,0,1),repeat=len(raw)))
            for A,B in ((a,b),(b,a)):
                for t in A-B:
                    self.assertTrue(any(tuple((x+y)%n for x,y in zip(t,k)) in B for k in offsets))

    def test_bounds(self):
        for k in [2,3]:
            a=eq.plan("0.125",".01",k,direction_bound="auto")
            self.assertEqual(a["allowance"],Q(135,1000))
            self.assertEqual(a["bound"],eq.integer_bound(k,a["rho"]/7))
            self.assertEqual(a["bits"],a["bound"].bit_length())
            b=eq.plan(".125",0,k,direction_bound=a["bound"])
            self.assertEqual(b["allowance"],Q(1,8))
        self.assertEqual(eq.plan(1,0,1,direction_bound="auto")["mode"],"continuous")
        for x in (True,-1,3.2,"xyz","auto"):
            with self.assertRaises(ValueError):
                eq.plan(0,0,2,direction_bound=x)
        with self.assertRaises(ValueError):
            eq.plan(0,0,1,(0,1,0),direction_bound=7)


def parse(text):
    out=[]
    stack=[out]
    for tok in re.findall(r"[()]|[^()\s]+",re.sub(r";[^\n]*","",text)):
        if tok=="(":
            stack.append([])
        elif tok==")":
            term=stack.pop()
            stack[-1].append(term)
        else:
            stack[-1].append(tok)
    assert len(stack)==1
    return out


def evaluate(x,env):
    if type(x)==str:
        if x in ("true","false"):
            return x=="true"
        return D(x) if x.isdecimal() else env[x]
    op=x[0]
    a=[evaluate(t,env) for t in x[1:]]
    if op=="=":
        return abs(a[0]-a[1])<D("1e-48")
    if op==">": return a[0]>a[1]
    if op=="<=": return a[0]<=a[1]
    if op==">=": return a[0]>=a[1]
    if op=="=>": return not a[0] or a[1]
    if op=="ite": return a[1] if a[0] else a[2]
    if op=="and": return all(a)
    if op=="or": return any(a)
    if op=="not": return not a[0]
    if op=="+": return sum(a)
    if op=="-": return -a[0] if len(a)==1 else a[0]-a[1]
    if op=="*": return a[0]*a[1]
    if op=="/": return a[0]/a[1]
    raise ValueError(op)


def independent_chart(direction,order):
    # Compute the transmitted vector directly from its tangential projection.
    # This uses no compiled kick denominator, rotation powers or stages.
    d=D
    u0=[(d(".043"),d("-.021")),(d(".018"),d(".052")),(d("-.033"),d(".009"))]
    ns=[d("1.42"),d("1.5"),d("1.47")]
    v=dict(screen=d(45),gap=d(6),tx=d(".01"),ty=d("-.012"),bx=d(".57"),by=d("-.37"),
           shiftx=d(-3),shifty=d(7),cut=d("-.5"),cosine=d(".6"),sine=d(".8"))
    x,y=v["bx"]+6*v["tx"],v["by"]+6*v["ty"]
    z=1/(1+v["tx"]**2+v["ty"]**2).sqrt()
    q,w=v["tx"]*z,v["ty"]*z
    v.update(sourceZ=z,startx=x,starty=y,momentumx=q,momentumy=w)
    for i,(exponent,j) in enumerate(zip(direction,order),1):
        r,s=u0[j]
        n=ns[j]
        v.update({f"home{i}x":r,f"home{i}y":s,f"slope2_{i}":r*r+s*s,f"n{i}":n})
        for _ in range(abs(exponent)):
            sn=v["sine"] if exponent>=0 else -v["sine"]
            r,s=v["cosine"]*r-sn*s,v["cosine"]*s+sn*r
        h=(n*n-q*q-w*w).sqrt()
        A,B=q+r*h,w+s*h
        c=r*A+s*B
        L=1+r*r+s*s
        root=(c*c+L*(1-A*A-B*B)).sqrt()
        z=(c+root)/L
        inc=h-r*q-s*w
        glass=(3+r*x+s*y)/inc
        a,b=x+glass*q,y+glass*w
        air=((v["gap"] if i<3 else v["screen"])-r*a-s*b)/z
        q,w=A-r*z,B-s*z
        x,y=a+air*q,b+air*w
        v.update({f"h{i}":h,f"inc{i}":inc,f"root{i}":root,f"kick{i}":h-z,
                  f"z{i}":z,f"glass{i}":glass,f"face{i}x":a,f"face{i}y":b,
                  f"air{i}":air,f"out{i}x":q,f"out{i}y":w,f"hit{i}x":x,f"hit{i}y":y})
    return v,(x+v["shiftx"],y+v["shifty"])


class GraphTests(unittest.TestCase):
    def test_signed_directions_and_optical_order(self):
        with localcontext() as ctx:
            ctx.prec=75
            for direction in [(5,-3,2),(-2,6,-1),(0,-4,1)]:
                results=set()
                for order in permutations(range(3)):
                    env,spot=independent_chart(direction,order)
                    results.add(spot)
                    for cfg in [dict(direction=direction),dict(direction_bound=6)]:
                        graph=parse(eq.compile_smt([spot],0,0,3,**cfg))
                        v=dict(env,forward=True,px=spot[0],py=spot[1])
                        for i,n in enumerate(direction,1):
                            v[f"negative{i}"]=n<0
                            for j in range(3):
                                v[f"pick{i}_{j}"]=bool(abs(n)&(1<<j))
                        for stmt in graph:
                            if stmt[0]=="assert" and stmt[1][0]!="forall":
                                self.assertTrue(evaluate(stmt[1],v))
                            if stmt[0]=="define-fun":
                                rules=stmt[-1][-1][1:]
                                for rule in rules:
                                    if rule[0]=="=" and isinstance(rule[1],str) and rule[1] not in v:
                                        v[rule[1]]=evaluate(rule[2],v)
                                    self.assertTrue(evaluate(rule,v),rule)
                                v["forward"]=False
                                self.assertTrue(evaluate(rules[-1],v))
                                v["px"]+=1
                                self.assertFalse(evaluate(rules[-1],v))
                                v["forward"]=True
                self.assertEqual(len(results),6)

    def test_unknown_bits_are_shared(self):
        graph=parse(eq.compile_smt([(0,0)],0,0,3,direction_bound=10**8))
        booleans={r[1] for r in graph if r[0]=="declare-fun" and r[-1]=="Bool"}
        self.assertEqual(len(booleans),3*(1+(10**8).bit_length()))
        local=next(r for r in graph if r[0]=="define-fun")
        self.assertTrue(booleans.isdisjoint(k for k,t in local[2]+local[-1][1]))
        self.assertEqual(len([r for r in graph if r[0]=="assert" and r[1][0]=="forall"]),2)

    def test_error_and_timeout_are_inconclusive(self):
        for exception in (subprocess.TimeoutExpired("z3",1),OSError()):
            with patch.object(smt.subprocess,"run",side_effect=exception):
                self.assertEqual(smt.decide([(0,0)],0,at_most=1)["status"],"UNKNOWN")
        with patch.object(smt.subprocess,"run",return_value=subprocess.CompletedProcess(
                 [],0,b'(:version "0")\n(error "bad formula")\nsat\n',b"")):
            self.assertEqual(smt.decide([(0,0)],0,at_most=1)["status"],"UNKNOWN")


@unittest.skipUnless(smt.Z3.is_file(),"project's isolated Z3 not installed")
class Backend(unittest.TestCase):
    def test_parse_all_modes(self):
        from research.full18.total_decision_2026_11_18.decision_backend import _arithmetic
        z3,_=_arithmetic()
        for kwargs in ({},{"direction":(-2,5,8)},{"direction_bound":0},
                       {"direction_bound":6},{"direction_bound":"auto"}):
            graph=z3.parse_smt2_string(eq.compile_smt([(1,2),(-2,3)],0,".01",**kwargs))
            self.assertEqual(sum(z3.is_quantifier(t) for t in graph),2)

    def test_real_interior_contact(self):
        # Rational family with unit direction in the last slot. Maximum
        # distance to the two endpoints occurs at the interior midpoint.
        scanner=dict(direction=(0,0,1),screen=40,gap=3,cut=Q(7,25),
                     home=[(0,0),(0,0),(Q(40,501),0)],indices=(1,1,"3/2"),
                     tilt=(0,0),source=(0,0),shift=(0,0))
        R=Q(4000,2499)
        p=[(R*7/25,t*R*24/25) for t in [1,-1]]
        e=6*R/5
        for points,eps,expected,why in [(p,e,"PASS",None),
                 (p,e-Q(1,10**14),"FAIL","entire_arc"),(p+[(10,10)],e,"FAIL","target_2")]:
            report=smt.check_arc(points,eps,scanner,budget_ms=4500)
            self.assertEqual((report["status"],report["reason"]),(expected,why))
            self.assertIsNotNone(report["version"])
            self.assertFalse(report["independently_verified"])
        # A failed air guard must not disappear when later rays are undefined.
        invalid=dict(scanner,home=[(".2",0),(0,0),(0,0)],indices=("3/2",1,1),
                     source=(5,0),gap=".5",direction=(1,0,0),cut=-1)
        q=smt.check_arc([(0,0)],R,invalid,budget_ms=4500)
        self.assertEqual((q["status"],q["reason"]),("FAIL","guard_5"))


if __name__=="__main__":
    unittest.main()
