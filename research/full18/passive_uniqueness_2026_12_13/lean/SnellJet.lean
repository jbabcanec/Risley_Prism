import Init

/-!
Exact three-prism ray equations through order two. Work in a commutative
ring with e^3 = 0, for example a ring of Taylor polynomials modulo e^3.
No division in a ring with zero divisors is implicit. The root guards are
units of the coefficients that must be cancelled at the flat, axial ray.
-/
namespace Wedge.Jet
open Lean.Grind

variable {R : Type} [CommRing R]

abbrev Vec (R : Type) := R × R
def dot (x y : Vec R) : R := x.1*y.1 + x.2*y.2
def scale (s : R) (x : Vec R) : Vec R := (s*x.1,s*x.2)
def add (x y : Vec R) : Vec R := (x.1+y.1,x.2+y.2)
def sub (x y : Vec R) : Vec R := (x.1-y.1,x.2-y.2)
def jet (e : R) (b l t : Vec R) := add (add b (scale e l)) (scale (e*e) t)
def UnitAt (x : R) := ∃ r : R, x*r = 1

/-- Exact stage, with the tilt height measured from the exit vertex.
The normal uses the tangent chart, u = e U. -/
structure Stage (R : Type) where
  n : R
  ell : R
  U : Vec R
  H : R
  Z : R
  v : Vec R
  w : Vec R
  t : R

namespace Stage
variable (a : Stage R)

def exitQ (e : R) (q : Vec R) := add q (scale ((a.H - a.Z)*e) a.U)
def exitP (p : Vec R) := add p (scale (3+a.t) a.v)
def next (p : Vec R) := add (a.exitP p) (scale (a.ell-a.t) a.w)

structure Valid (e : R) (p q : Vec R) : Prop where
  glass : a.H*a.H = a.n*a.n - dot q q
  air : a.Z*a.Z = 1 - dot (a.exitQ e q) (a.exitQ e q)
  inside : scale a.H a.v = q
  outside : scale a.Z a.w = a.exitQ e q
  hit : a.t = e * dot a.U (a.exitP p)
  hH : UnitAt a.H
  hZ : UnitAt a.Z
  posH : UnitAt (a.H+a.n)
  posZ : UnitAt (a.Z+1)

def kick (x : Vec R) := add x (scale (a.n-1) a.U)
def linear (l x : Vec R) (r : R) :=
  add (add l (scale (3*r) x)) (scale a.ell (a.kick x))
def quad (b t x : Vec R) (r : R) :=
  sub t (scale ((a.n-1) * dot a.U b) (add (scale r x) a.U))

end Stage

private theorem cancel {a b h : R} (u : UnitAt h) (eq : h*a = h*b) : a = b := by
  obtain ⟨r,hr⟩ := u
  have k := congrArg (fun x => x*r) eq
  grind only

private theorem root {e H n : R} (nil : e*e*e = 0) (x : Vec R)
    (sq : H*H = n*n - dot (scale e x) (scale e x))
    (guard : UnitAt (H+n)) : e*H = e*n := by
  apply cancel guard
  simp only [dot, scale] at sq
  grind only

/-- The third-order correction from converting sine to tangent vanishes. -/
theorem slope_chart {e c : R} (nil : e*e*e = 0) (u x : Vec R)
    (sq : c*c = 1 - dot (scale e x) (scale e x))
    (pos : UnitAt (c+1)) (uc : UnitAt c)
    (eq : scale c u = scale e x) : u = scale e x := by
  have r := root (n:=1) nil x (by simpa only [Semiring.mul_one] using sq) pos
  simp only [scale, Prod.mk.injEq] at eq
  apply Prod.ext <;> apply cancel uc <;> simp only [scale] <;> grind only

private theorem ratio {e H n r : R} (u : UnitAt H) (h : e*H = e*n)
    (rn : n*r = 1) (v x : Vec R) (eq : scale H v = scale e x) :
    v = scale (e*r) x := by
  simp only [scale, Prod.mk.injEq] at eq
  apply Prod.ext <;> apply cancel u <;> simp only [scale] <;> grind only

namespace Stage
variable (a : Stage R) {e : R}

theorem directions (nil : e*e*e = 0) (p x : Vec R) (r : R) (nr : a.n*r = 1)
    (v : a.Valid e p (scale e x)) :
    a.exitQ e (scale e x) = scale e (a.kick x) ∧
    a.v = scale (e*r) x ∧ a.w = scale e (a.kick x) := by
  have h := root nil x v.glass v.posH
  let y := add x (scale (a.H-a.Z) a.U)
  have ex : a.exitQ e (scale e x) = scale e y := by
    apply Prod.ext <;> simp only [y, exitQ, add, scale] <;> grind only
  have z := root (n:=1) (H:=a.Z) nil y (by rw [← ex,Semiring.mul_one]; exact v.air) v.posZ
  have out : a.exitQ e (scale e x) = scale e (a.kick x) := by
    apply Prod.ext <;> simp only [exitQ, kick, add, scale] <;> grind only
  refine ⟨out, ratio v.hH h nr _ _ v.inside, ?_⟩
  have w := ratio v.hZ z (r:=1) (Semiring.mul_one 1) a.w (a.kick x) (v.outside.trans out)
  simpa only [Semiring.mul_one] using w

theorem height (nil : e*e*e = 0) (b l t x : Vec R) (r : R)
    (hit : a.t = e * dot a.U (a.exitP (jet e b l t)))
    (inside : a.v = scale (e*r) x) :
    e * a.t = e * e * dot a.U b := by
  have eh := congrArg (fun z => e*z) hit
  simp only [exitP, inside, jet, dot, scale, add] at eh ⊢
  grind only

private theorem coord (n r e height s u b l t x ell : R)
    (nr : n*r = 1) (eq : e*height = e*e*s) :
    b + e*l + e*e*t + (3+height)*(e*r*x) + (ell-height)*(e*(x+(n-1)*u)) =
    b + e*(l+3*r*x+ell*(x+(n-1)*u)) + e*e*(t-(n-1)*s*(r*x+u)) := by
  grind only

/-- The exact stage determines both coefficients, including the correction
from the actual plane intersection. -/
theorem transfer (nil : e*e*e = 0) (b l t x : Vec R) (r : R) (nr : a.n*r = 1)
    (v : a.Valid e (jet e b l t) (scale e x)) :
    a.exitQ e (scale e x) = scale e (a.kick x) ∧
    a.next (jet e b l t) = jet e b (a.linear l x r) (a.quad b t x r) := by
  obtain ⟨k,inside,outside⟩ := a.directions nil _ _ r nr v
  have h := a.height nil _ _ _ _ _ v.hit inside
  refine ⟨k, ?_⟩
  apply Prod.ext <;>
    simp only [next, exitP, inside, outside, jet, kick, linear, quad, scale, add, sub] <;>
    exact coord _ _ _ _ _ _ _ _ _ _ _ nr h

end Stage
/-- True first flat-face entrance, with incident momentum e x and
source position b. The source is six axial units upstream. -/
structure Launch (e : R) (b x p : Vec R) (z : R) : Prop where
  unit : z*z = 1 - dot (scale e x) (scale e x)
  positive : UnitAt (z+1)
  forward : UnitAt z
  ray : scale z (sub p b) = scale 6 (scale e x)

theorem entrance {e z : R} {b x p : Vec R} (nil : e*e*e = 0)
    (launch : Launch e b x p z) :
    p = jet e b (scale 6 x) (0,0) := by
  have h := root (n:=1) nil x (by simpa only [Semiring.mul_one] using launch.unit) launch.positive
  have v := launch.ray
  simp only [scale, sub, Prod.mk.injEq] at v
  apply Prod.ext <;> apply cancel launch.forward <;>
    simp only [jet, add, scale] <;> grind only

/-- Three ordered stages. The exit of each prism is the input of the next. -/
structure ValidTriple (a b c : Stage R) (e : R) (p x : Vec R) : Prop where
  gap : a.ell = b.ell
  v1 : a.Valid e p (scale e x)
  v2 : b.Valid e (a.next p) (a.exitQ e (scale e x))
  v3 : c.Valid e (b.next (a.next p)) (b.exitQ e (a.exitQ e (scale e x)))

/-- In the notation of rank_bridge.md Eq. (4), the three occurrences
of quad subtract the physical tilted-face terms in order. -/
theorem three_prism (a b c : Stage R) (origin x p : Vec R)
    (z e r s t : R) (nil : e*e*e = 0)
    (launch : Launch e origin x p z) (v : ValidTriple a b c e p x)
    (r1 : a.n*r = 1) (r2 : b.n*s = 1) (r3 : c.n*t = 1) :
    let y := a.kick x
    let w := b.kick y
    let linear := c.linear (b.linear (a.linear (scale 6 x) x r) y s) w t
    let quadratic := c.quad origin (b.quad origin (a.quad origin (0,0) x r) y s) w t
    c.next (b.next (a.next p)) = jet e origin linear quadratic := by
  have p0 := entrance nil launch
  have ⟨_,v1,v2,v3⟩ := v
  rw [p0] at v1
  obtain ⟨k1,m1⟩ := a.transfer nil _ _ _ _ _ r1 v1
  rw [p0,m1,k1] at v2
  obtain ⟨k2,m2⟩ := b.transfer nil _ _ _ _ _ r2 v2
  rw [p0,m1,k1,m2,k2] at v3
  obtain ⟨_,m3⟩ := c.transfer nil _ _ _ _ _ r3 v3
  rw [p0,m1,m2,m3]

/-- The source and three first-order kicks give exactly the levers
B₀ and L₁,L₂,L₃ of the limiting rank witness. -/
theorem levers (a b c : Stage R) (x : Vec R) (r s t : R) (gap : a.ell = b.ell) :
    let g := a.ell
    let d := c.ell
    let L1 := d + 2*g + 3*s + 3*t
    let L2 := d + g + 3*t
    let B0 := 6 + 2*g + d + 3*(r+s+t)
    c.linear (b.linear (a.linear (scale 6 x) x r) (a.kick x) s) (b.kick (a.kick x)) t =
      add (add (add (scale B0 x) (scale ((a.n-1)*L1) a.U))
        (scale ((b.n-1)*L2) b.U)) (scale ((c.n-1)*d) c.U) := by
  apply Prod.ext <;> simp only [Stage.linear, Stage.kick, add, scale, gap] <;> grind only

/-- At fixed normalized amplitude A, the physical tilt is U = A/((n-1)L).
Here m is 1/L and k is 1/(n-1). -/
structure Amplitude (a : Stage R) (A : Vec R) (m k : R) : Prop where
  contrast : (a.n-1)*k = 1
  slope : a.U = scale (k*m) A

theorem normalized_kick {a : Stage R} {A : Vec R} {m k : R}
    (h : Amplitude a A m k) (x : Vec R) :
    a.kick x = add x (scale m A) := by
  have hn := h.contrast
  apply Prod.ext <;> simp only [Stage.kick, h.slope, add, scale] <;> grind only

/-- The self coefficient k m² and the coefficient r m multiplying the
incident momentum. Substituting the earlier normalized kicks into x gives
all cross coefficients mᵢ rⱼ mⱼ. -/
def subtractTerm (b t x A : Vec R) (r m k : R) : Vec R :=
  sub t (scale (dot A b) (add (scale (r*m) x) (scale (k*m*m) A)))

theorem normalized_quad {a : Stage R} {A : Vec R} {m k : R}
    (h : Amplitude a A m k) (b t x : Vec R) (r : R) :
    a.quad b t x r = subtractTerm b t x A r m k := by
  have hn := h.contrast
  apply Prod.ext <;>
    simp only [Stage.quad, h.slope, subtractTerm, dot, add, scale, sub] <;> grind only

/-- A normalized three-prism expression including both source coordinates
and the exact coefficient of degree two. -/
theorem normalized_triple (a b c : Stage R) (o x p A B C : Vec R)
    (z e r s t i j k l m n : R) (nil : e*e*e = 0)
    (launch : Launch e o x p z) (v : ValidTriple a b c e p x)
    (r1 : a.n*r = 1) (r2 : b.n*s = 1) (r3 : c.n*t = 1)
    (h1 : Amplitude a A i l) (h2 : Amplitude b B j m) (h3 : Amplitude c C k n)
    (L1 : (c.ell + 2*a.ell + 3*s + 3*t)*i = 1)
    (L2 : (c.ell + a.ell + 3*t)*j = 1) (L3 : c.ell*k = 1) :
    let B0 := 6 + 2*a.ell + c.ell + 3*(r+s+t)
    let y := add x (scale i A)
    let w := add y (scale j B)
    let T1 := subtractTerm o (0,0) x A r i l
    let T2 := subtractTerm o T1 y B s j m
    c.next (b.next (a.next p)) =
      jet e o (add (add (add (scale B0 x) A) B) C) (subtractTerm o T2 w C t k n) := by
  have restore {a : Stage R} {A : Vec R} {i l : R} (L : R)
      (h : Amplitude a A i l) (inv : L*i = 1) : scale ((a.n-1)*L) a.U = A := by
    have hn := h.contrast
    apply Prod.ext <;> simp only [h.slope, scale] <;> grind only
  have lin := levers a b c x r s t v.gap
  dsimp only at lin ⊢
  rw [restore _ h1 L1, restore _ h2 L2, restore _ h3 L3] at lin
  have triple := three_prism a b c o x p z e r s t nil launch v r1 r2 r3
  dsimp only at triple
  rw [lin,normalized_quad h3,normalized_quad h2,normalized_quad h1,
    normalized_kick h2,normalized_kick h1] at triple
  exact triple

/-- Differentiation with a second, independent first-order infinitesimal.
It converts the inverse lever and contrast coefficients to logarithmic
derivatives without division by either infinitesimal. -/
theorem inverse_variation (d a b da : R) (dd : d*d = 0) (ab : a*b = 1) :
    (a+d*da)*(b-d*(da*b)*b) = 1 := by grind only

theorem self_variation (d k m dk dm : R) (dd : d*d = 0) :
    (k-d*dk*k)*(m-d*dm*m)*(m-d*dm*m) =
      k*m*m + d*((-dk-2*dm)*(k*m*m)) := by grind only

theorem cross_variation (d i r j di dr dj : R) (dd : d*d = 0) :
    (i-d*di*i)*(r-d*dr*r)*(j-d*dj*j) =
      i*r*j + d*((-di-dr-dj)*(i*r*j)) := by grind only

#print axioms normalized_triple
#print axioms inverse_variation
#print axioms self_variation
#print axioms cross_variation

end Wedge.Jet

#print axioms Wedge.Jet.slope_chart
#print axioms Wedge.Jet.Stage.transfer
#print axioms Wedge.Jet.three_prism
#print axioms Wedge.Jet.levers
