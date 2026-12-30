"""Propose exact quadratic-field witnesses for FoldData.lean.

Run from the repository root. Only stdout is used. Generated data are
independently checked by Lean against the limiting coefficient formulas.
"""
from fractions import Fraction as F
from math import lcm
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "passive_uniqueness_2026_12_13"))
import check_fold as c

rows = c.rows()
minus, zero, plus = [c.jacobian(rows,t) for t in (-1,0,1)]
lo, mid, hi = map(c.determinant,(minus,zero,plus))
a, b = (hi+lo)/2-mid,(hi-lo)/2
A = lcm((b/a).denominator,(mid/a).denominator)
B, C = int(b/a*A), int(mid/a*A)
D = B*B-4*A*C


class K:
    def __init__(self,x,y=0):
        self.x, self.y = F(x), F(y)

    def __add__(self,t):
        q = cast(t)
        return K(self.x+q.x,self.y+q.y)

    __radd__ = __add__

    def __neg__(self):
        return K(-self.x,-self.y)

    def __sub__(self,t):
        return self+(-t)

    def __mul__(self,t):
        q = cast(t)
        return K(self.x*q.x+D*self.y*q.y,self.x*q.y+self.y*q.x)

    __rmul__ = __mul__

    def inv(self):
        n = self.x*self.x-D*self.y*self.y
        return K(self.x/n,-self.y/n)

    def __bool__(self):
        return bool(self.x or self.y)

    def __str__(self):
        assert self.x.denominator == self.y.denominator == 1
        return f"⟨{self.x},{self.y}⟩"


def cast(x):
    return x if isinstance(x,K) else K(x)


def solve(matrix):
    n = len(matrix)
    data = [xs[:] + [K(int(i==j)) for j in range(n)] for i,xs in enumerate(matrix)]
    for i in range(n):
        j = next(j for j in range(i,n) if data[j][i])
        data[i],data[j] = data[j],data[i]
        inv = data[i][i].inv()
        data[i] = [x*inv for x in data[i]]
        for j in range(n):
            if j != i:
                h = data[j][i]
                data[j] = [x-h*y for x,y in zip(data[j],data[i])]
    return [xs[n:] for xs in data]


def scale(xs):
    return lcm(*(d for x in xs for d in (cast(x).x.denominator,cast(x).y.denominator)))


def vector(name,xs):
    print("def "+name+" (i : Nat) : Co := (["+','.join(str(cast(x)) for x in xs)+"] : List Co).getD i 0")


def matrix(name,xss):
    rec = ",\n    ".join("["+",".join(str(cast(x)) for x in xs)+"]" for xs in xss)
    print("def "+name+" (i j : Nat) : Co :=\n  let v : List (List Co) :=\n    ["+rec+"]\n  (v.getD i []).getD j 0")


def at(x,y):
    return cast(x)+(cast(y)-cast(x))*u


u = K(F(-B,2*A),F(1,2*A))
raw = [[at(x,y) for x,y in zip(xs,ys)] for xs,ys in zip(zero,plus)]
basis = [[int(i==j) for j in range(7)] for i in range(7)]
raw_d = list(zip(*[[at(x.b,y.b) for x,y in zip(c.coefficients(0,v),c.coefficients(1,v))] for v in basis]))
wscale = scale([h for _,w in rows for h in w])
dscale = scale(sum(map(list,raw_d),[]))
jscale = wscale*dscale*scale([h for v,_ in rows for h in v])
J = [[jscale*x for x in xs] for xs in raw]
Jp = [xs[:] for xs in J]
Jp[8] = [K(int(j==16)) for j in range(18)]
inv = solve(Jp)
R0 = [xs[8] for xs in inv]
T0 = [[v if j!=8 else K(0) for j,v in enumerate(xs)] for xs in inv]
L0 = [K(int(j==8)) - sum(J[8][k]*T0[k][j] for k in range(18)) for j in range(18)]
s = scale(sum(T0,[])+R0)
R = [x*s for x in R0]
T = [[x*s for x in xs] for xs in T0]
L = [x*scale(L0) for x in L0]
assert not any(sum(x*y for x,y in zip(xs,R)) for xs in J)
v = R[11:]
n,g,d = list(map(F,(F(4,3),F(7,5),F(3,2)))),F(6),F(100)
ell = [d+(2-j)*g+sum(3/x for x in n[j+1:]) for j in range(3)]
ell1 = [(v[4]+v[3]*(2-j)-sum(v[k]*(3/n[k]**2) for k in range(j+1,3)))*(1/ell[j]) for j in range(3)]
ell2 = [sum(v[k]*v[k]*(6/n[k]**3) for k in range(j+1,3))*(1/ell[j]) for j in range(3)]
dd = []
for j in range(3):
    for i in range(j+1):
        f = n[j]-int(i==j)
        r,t,h = ell1[i],ell1[j],v[j]*(1/f)
        total = h+r+t
        dd.append((total*total+h*h+r*r+t*t-ell2[i]-ell2[j])*(1/(f*ell[i]*ell[j])))
for e,dx in [(u,v[5]),(K(0),v[6])]:
    for j in range(3):
        r,h = ell1[j],v[j]*(1/n[j])
        total = h+r
        dd.append((e*(total*total+h*h+r*r-ell2[j])-2*dx*total)*(1/(n[j]*ell[j])))
hs = scale(dd)
print("""import FoldArithmetic

/-! Exact witnesses for both roots, generated with fold_data.py.
Their defining coefficient equations and all linear identities are
checked below by reduction in the kernel. -/
namespace Wedge.Fold
open Wedge.Minor
set_option maxRecDepth 12000
set_option maxHeartbeats 4000000
""")
for name,x in [("ws",wscale),("ds",dscale),("js",jscale),("hs",hs),("pivot",s)]:
    print(f"def {name} : Int := {x}")
matrix("W",[[wscale*x for x in w] for _,w in rows])
matrix("D",[[dscale*x for x in xs] for xs in raw_d])
matrix("J",J)
matrix("T",T)
vector("R",R)
vector("L",L)
vector("H",[hs*x for x in dd])
print("""
def weightTest : Bool := (List.range 18).all fun i => (List.range 12).all fun j =>
  matchQ (lift (weight i j)) (W i j) ws

def derivativeTest : Bool := (List.range 12).all fun i => (List.range 7).all fun j =>
  matchQ (dCoeff i j) (D i j) ds

def curvatureTest : Bool := (List.range 12).all fun i => matchQ (ddCoeff R i) (H i) hs

def jacTest : Bool := (List.range 18).all fun i => (List.range 18).all fun j =>
  matchQ (if j < 11 then lift (linear i j) else
    ⟨sumN 12 (fun k => W i k * D k (j-11)), ws*ds⟩) (J i j) js

def inverseTest : Bool := (List.range 18).all fun i => (List.range 18).all fun j =>
  decide (sumN 18 (fun k => T i k * J k j) =
    (if i = j then ic pivot else 0) - (if j = 16 then R i else 0))

def kernelTest : Bool := (List.range 18).all fun i =>
  decide (sumN 18 (fun j => J i j * R j) = 0) &&
  decide (sumN 18 (fun j => L j * J j i) = 0)

def second : Co := sumN 18 fun i => L i * (sumN 12 fun j => W i j * H j)
def crossing : Co := sumN 18 fun i => L i * (sumN 18 fun j => ic (J i j).b * R j)

theorem checkedW : weightTest = true := by decide +kernel
theorem checkedD : derivativeTest = true := by decide +kernel
theorem checkedH : curvatureTest = true := by decide +kernel
theorem checkedJ : jacTest = true := by decide +kernel
theorem checkedT : inverseTest = true := by decide +kernel
theorem checkedK : kernelTest = true := by decide +kernel
theorem checkedS : R 16 = ic pivot ∧ pivot ≠ 0 ∧ norm second ≠ 0 ∧ norm crossing ≠ 0 := by
  decide +kernel

#print axioms checkedW
#print axioms checkedD
#print axioms checkedH
#print axioms checkedJ
#print axioms checkedT
#print axioms checkedK
#print axioms checkedS
end Wedge.Fold""")
