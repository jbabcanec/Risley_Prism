import GermRay

/-! The vertical derivative of the normalized quadratic coefficient.

All differentiations use HasDerivAt at the actual axial base point.
Fixed data need only be constant on the local vertical line, with no
restriction on their dependence away from the axis.
-/
open Filter Topology
noncomputable section
namespace Wedge.GermJet.Variation
open Wedge.GermJet Wedge.Jet
set_option maxHeartbeats 800000

abbrev atOrigin (v : Vec A) : Vec ℝ := vec (ev 0) v
def dVec (v : Vec A) : Vec ℝ := (vertical v.1 0, vertical v.2 0)
def Fixed (v : Vec A) : Prop :=
  ∀ᶠ s : ℝ in 𝓝 0, vec (ev (0,s)) v = atOrigin v

theorem dAdd (a b : A) : vertical (a+b) 0 = vertical a 0 + vertical b 0 :=
  (vertical_spec (a+b)).self_of_nhds.unique
    ((vertical_spec a).self_of_nhds.add (vertical_spec b).self_of_nhds)

theorem dSub (a b : A) : vertical (a-b) 0 = vertical a 0 - vertical b 0 :=
  (vertical_spec (a-b)).self_of_nhds.unique
    ((vertical_spec a).self_of_nhds.sub (vertical_spec b).self_of_nhds)

theorem dMul (a b : A) :
    vertical (a*b) 0 = vertical a 0 * ev 0 b + ev 0 a * vertical b 0 :=
  (vertical_spec (a*b)).self_of_nhds.unique
    ((vertical_spec a).self_of_nhds.mul (vertical_spec b).self_of_nhds)

theorem dConst {a : A} {c : ℝ} (h : ∀ᶠ s : ℝ in 𝓝 0, ev (0,s) a=c) :
    vertical a 0=0 :=
  (vertical_spec a).self_of_nhds.unique
    ((hasDerivAt_const (0:ℝ) c).congr_of_eventuallyEq h)

theorem dZero : dVec (0,0)=(0,0) := by
  have h : vertical 0 0=0 := dConst (c:=0) (Eventually.of_forall (fun _ => rfl))
  simp only [dVec,h]

theorem Fixed.flat {a : Vec A} (h : Fixed a) : dVec a=(0,0) :=
  Prod.ext (dConst (c:=ev 0 a.1) (h.mono fun _ e => congrArg Prod.fst e))
    (dConst (c:=ev 0 a.2) (h.mono fun _ e => congrArg Prod.snd e))

theorem dDot {a b : Vec A} (ha : Fixed a) (hb : Fixed b) :
    vertical (dot a b) 0=0 := by
  apply dConst (c:=dot (atOrigin a) (atOrigin b))
  filter_upwards [ha,hb] with s ea eb
  rw [map_dot,ea,eb]

theorem dAddV (a b : Vec A) : dVec (add a b)=add (dVec a) (dVec b) :=
  Prod.ext (dAdd _ _) (dAdd _ _)

theorem dSubV (a b : Vec A) : dVec (sub a b)=sub (dVec a) (dVec b) :=
  Prod.ext (dSub _ _) (dSub _ _)

theorem dScale (a : A) (v : Vec A) :
    dVec (scale a v) = add (scale (vertical a 0) (atOrigin v)) (scale (ev 0 a) (dVec v)) :=
  Prod.ext (dMul _ _) (dMul _ _)

theorem dFrozenScale {v : Vec A} (a : A) (h : Fixed v) :
    dVec (scale a v) = scale (vertical a 0) (atOrigin v) := by
  rw [dScale,h.flat]
  simp [add,scale]

theorem dFrozenDot {a b : Vec A} (ha : Fixed a) (hb : Fixed b) (v : Vec A) :
    dVec (scale (dot a b) v) = scale (dot (atOrigin a) (atOrigin b)) (dVec v) := by
  rw [dScale,dDot ha hb,map_dot]
  simp [add,scale,atOrigin]

theorem dAxial {x : Vec A} (a : A) (h : atOrigin x=(0,0)) :
    dVec (scale a x) = scale (ev 0 a) (dVec x) := by
  rw [dScale,h]
  simp [add,scale]

/-- A local inverse identity on the vertical line, without assuming
global inverses for the analytic ring. -/
def Inverse (a b : A) : Prop :=
  ∀ᶠ s : ℝ in 𝓝 0, ev (0,s) a * ev (0,s) b = 1

theorem dInverse {a b : A} (h : Inverse a b) :
    vertical b 0 = -(vertical a 0 * ev 0 b) * ev 0 b := by
  have id : ev 0 a * ev 0 b=1 := h.self_of_nhds
  have z : vertical (a*b) 0=0 :=
    dConst (c:=1) (by filter_upwards [h] with s eq; rw [map_mul,eq])
  rw [dMul] at z
  grind only

theorem selfRate {L I k i : A} (lk : Inverse L k) (ii : Inverse I i) :
    vertical (k*i*i) 0 =
      (-vertical L 0 * ev 0 k - 2 * vertical I 0 * ev 0 i) * ev 0 (k*i*i) := by
  simp only [dMul,dInverse lk,dInverse ii,map_mul]
  ring

theorem crossRate {I R J i r j : A} (ii : Inverse I i) (rr : Inverse R r) (jj : Inverse J j) :
    vertical (i*r*j) 0 =
      (-vertical I 0 * ev 0 i - vertical R 0 * ev 0 r - vertical J 0 * ev 0 j) * ev 0 (i*r*j) := by
  simp only [dMul,dInverse ii,dInverse rr,dInverse jj,map_mul]
  ring

#print axioms dInverse
#print axioms selfRate
#print axioms crossRate
end Wedge.GermJet.Variation

namespace Wedge.GermJet.Variation
open Wedge.GermJet Wedge.Jet
set_option maxHeartbeats 800000

/-- Three beam coefficients followed by the six ordered coefficients
11, 12, 22, 13, 23, 33. The signs include the tilted-exit correction. -/
def columns {R : Type} [CommRing R] (b x U V W : Vec R)
    (u v w a11 a12 a22 a13 a23 a33 : R) : Vec R :=
  let p := add (scale u x) (scale a11 U)
  let q := add (scale v x) (add (scale a12 U) (scale a22 V))
  let z := add (scale w x) (add (add (scale a13 U) (scale a23 V)) (scale a33 W))
  sub (sub (sub (0,0) (scale (dot U b) p)) (scale (dot V b) q)) (scale (dot W b) z)

/-- Expand the incoming directions exactly before differentiating.
Only polynomial identities are used. -/
theorem regroup {R : Type} [CommRing R] (r s t i j k l m n : R)
    (b x U V W : Vec R) :
    let y := add x (scale i U)
    let w := add y (scale j V)
    let T1 := subtractTerm b (0,0) x U r i l
    let T2 := subtractTerm b T1 y V s j m
    subtractTerm b T2 w W t k n =
      columns b x U V W (r*i) (s*j) (t*k)
        (l*i*i) (i*s*j) (m*j*j) (i*t*k) (j*t*k) (n*k*k) := by
  apply Prod.ext <;> simp only [columns,subtractTerm,scale,add,sub] <;> ring

theorem dColumns (u v w a11 a12 a22 a13 a23 a33 : A) {b x U V W : Vec A}
    (hb : Fixed b) (hu : Fixed U) (hv : Fixed V) (hw : Fixed W) (hx : atOrigin x=(0,0)) :
    dVec (columns b x U V W u v w a11 a12 a22 a13 a23 a33) =
      columns (atOrigin b) (dVec x) (atOrigin U) (atOrigin V) (atOrigin W)
        (ev 0 u) (ev 0 v) (ev 0 w)
        (vertical a11 0) (vertical a12 0) (vertical a22 0)
        (vertical a13 0) (vertical a23 0) (vertical a33 0) := by
  simp only [columns,dSubV,dZero,dFrozenDot hu hb,dFrozenDot hv hb,dFrozenDot hw hb,
    dAddV,dAxial _ hx,dFrozenScale _ hu,dFrozenScale _ hv,dFrozenScale _ hw]

/-- The actual vertical derivative of the normalized quadratic term
returned by normalized_triple from SnellJet. No finite differences or
formal differentiation rules are inputs. -/
theorem vertical_quadratic (r s t i j k l m n : A) (b x U V W : Vec A)
    (hb : Fixed b) (hu : Fixed U) (hv : Fixed V) (hw : Fixed W)
    (hx : vec (ev 0) x=(0,0)) :
    let y := add x (scale i U)
    let w := add y (scale j V)
    let T1 := subtractTerm b (0,0) x U r i l
    let T2 := subtractTerm b T1 y V s j m
    let Q := subtractTerm b T2 w W t k n
    (vertical Q.1 0,vertical Q.2 0) =
      columns (atOrigin b) (dVec x) (atOrigin U) (atOrigin V) (atOrigin W)
        (ev 0 (r*i)) (ev 0 (s*j)) (ev 0 (t*k))
        (vertical (l*i*i) 0) (vertical (i*s*j) 0) (vertical (m*j*j) 0)
        (vertical (i*t*k) 0) (vertical (j*t*k) 0) (vertical (n*k*k) 0) := by
  have eq := congrArg dVec (regroup r s t i j k l m n b x U V W)
  exact eq.trans (dColumns _ _ _ _ _ _ _ _ _ hb hu hv hw hx)

#print axioms regroup
#print axioms dColumns
#print axioms vertical_quadratic
end Wedge.GermJet.Variation

