import Ranks

/-! Direct integer checks for the nine-exposure limiting fold. The
quadratic coordinate z satisfies z² = disc. Both signs are retained.
Entries are stored without cancellation, so the checker tests every
denominator before taking an equality by cross multiplication. -/
namespace Wedge.Fold
open Wedge.Minor Wedge.Minor.Fr

def A : Int := 108913548711067823773738454148153902465826929790691604118750000
def B : Int := -20574630701975442500557671519838839826282049899568536975555125
def C : Int := 406409255094621037893787124505046560525033963534071817348413
def disc : Int := B*B-4*A*C

structure Co where
  a : Int
  b : Int
  deriving DecidableEq

instance : Zero Co := ⟨⟨0,0⟩⟩
def ic (k : Int) : Co := ⟨k,0⟩
instance : Add Co := ⟨fun x y => ⟨x.a+y.a,x.b+y.b⟩⟩
instance : Neg Co := ⟨fun x => ⟨-x.a,-x.b⟩⟩
instance : Sub Co := ⟨fun x y => x + -y⟩
instance : Mul Co := ⟨fun x y => ⟨x.a*y.a+disc*x.b*y.b,x.a*y.b+x.b*y.a⟩⟩
def norm (x : Co) := x.a*x.a-disc*x.b*x.b

structure Q where
  num : Co
  den : Int

instance : Add Q := ⟨fun x y => ⟨x.num*ic y.den+y.num*ic x.den,x.den*y.den⟩⟩
instance : Neg Q := ⟨fun x => ⟨-x.num,x.den⟩⟩
instance : Sub Q := ⟨fun x y => x + -y⟩
instance : Mul Q := ⟨fun x y => ⟨x.num*y.num,x.den*y.den⟩⟩
def lift (f : Fr) : Q := ⟨ic f.num,f.den⟩
def const (v : Co) : Q := ⟨v,1⟩
def u : Q := ⟨⟨-B,1⟩,2*A⟩
def matchQ (q : Q) (v : Co) (d : Int) : Bool :=
  q.den != 0 && d != 0 && decide (q.num * ic d = v * ic q.den)

/-- Taylor rows of R(λz) and R(λz)(1,j/10) for λ=1,5,25.
The time degree is k, and prism j is numbered from zero. -/
def spin (j : Nat) : Nat → Fr × Fr
  | 0 => (z 1,z 0)
  | k+1 =>
    let r := spin j k
    let f : Fr := ⟨if j = 0 then 1 else if j = 1 then 5 else 25,k+1⟩
    (-f*r.2,f*r.1)
def wave (a k j : Nat) : Fr :=
  let t : Fr := ⟨j+1,10⟩
  let r := spin j k
  if a = 0 then r.1-t*r.2 else r.2+t*r.1

def linear (row col : Nat) : Fr :=
  let a := row/9
  let k := row%9
  if col < 2 then if k = 0 ∧ col = a then z 1 else z 0
  else if col < 5 then
    let r := spin (col-2) k
    if a = 0 then r.1 else r.2
  else if col < 8 then
    let r := spin (col-5) k
    if a = 0 then -r.2 else r.1
  else if k = 0 then z 0
  else if a = 0 then -wave 1 (k-1) (col-8)
  else wave 0 (k-1) (col-8)

def pair (col : Nat) : Nat × Nat :=
  if col = 0 then (0,0) else if col < 3 then (col-1,1) else (col-3,2)

def conv (a k i j : Nat) : Nat → Fr
  | 0 => z 0
  | m+1 => conv a k i j m + wave a m i * wave 0 (k-m) j

/-- W with the signs of the two negative terms in the limiting map. -/
def weight (row col : Nat) : Fr :=
  let a := row/9
  let k := row%9
  let p := pair col
  if col < 6 then -conv a k p.1 p.2 (k+1)
  else if (col-6)/3 = a then -wave 0 k (col%3) else z 0

def reciprocal (j : Nat) := z 1 / (index j * lever j)
def beamD (h j : Nat) : Fr :=
  let ν := if h = j then z 1 / index j else z 0
  (-(ν + dlog h j)) * reciprocal j

/-- Derivative of the twelve coefficients in the last seven variables.
dc and dlog are the original verified chart formulas. -/
def dCoeff (col h : Nat) : Q :=
  let p := pair col
  if col < 6 then
    if h < 5 then lift (dc h p.1 p.2) else lift (z 0)
  else if h < 5 then
    if col < 9 then u * lift (beamD h (col%3)) else lift (z 0)
  else if (col-6)/3 = h-5 then lift (reciprocal (col%3)) else lift (z 0)

/-- First and second changes in a lever, divided by its value. -/
def ellD (v : Nat → Co) (j : Nat) : Q :=
  let d := fun h => const (v (11+h)) * lift (dlog h j)
  d 0 + d 1 + d 2 + d 3 + d 4

def ellDD (v : Nat → Co) (j : Nat) : Q :=
  let e := fun h =>
    let n := index h
    let r := v (11+h)
    if j < h then const (r*r) * lift (z 6 / (n*n*n*lever j)) else lift (z 0)
  e 1 + e 2

/-- Exact directional second derivative of the twelve rational factors.
For the reciprocal of a product the log derivative contributes twice,
once squared and once differentiated. -/
def ddCoeff (v : Nat → Co) (col : Nat) : Q :=
  let two := lift (z 2)
  if col < 6 then
    let i := (pair col).1
    let j := (pair col).2
    let f := if i = j then index j - z 1 else index j
    let ν := const (v (11+j)) * lift (z 1 / f)
    let r := ellD v i
    let s := ellD v j
    let t := ν+r+s
    lift (z 1 / (f*lever i*lever j)) *
      (t*t + ν*ν + r*r + s*s - ellDD v i - ellDD v j)
  else
    let j := col%3
    let ν := const (v (11+j)) * lift (z 1 / index j)
    let r := ellD v j
    let t := ν+r
    let e := if col < 9 then u else lift (z 0)
    lift (reciprocal j) * (e*(t*t+ν*ν+r*r-ellDD v j) -
      two*const (v (16+(col-6)/3))*t)

theorem positive : 0 < A ∧ B < 0 ∧ 0 < disc ∧ disc < B*B := by decide +kernel
#print axioms positive
end Wedge.Fold
