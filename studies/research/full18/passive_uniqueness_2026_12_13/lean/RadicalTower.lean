import OpticalBridge

/-! Direct last-axis obstruction via successive field extensions.
lean. No conjugation maps are needed.
All fields are represented as subfields of a common field of germs. -/

namespace Wedge.Radicals
open Lean.Grind Wedge.Terminal Wedge.LastAxis

variable {K : Type} [Field K]

/-- Subfield specified by closure in the ambient field. -/
structure Base (K : Type) [Field K] where
  mem : K → Prop
  zero : mem 0
  one : mem 1
  add : ∀ {x y}, mem x → mem y → mem (x + y)
  sub : ∀ {x y}, mem x → mem y → mem (x - y)
  mul : ∀ {x y}, mem x → mem y → mem (x * y)
  inv : ∀ {x}, mem x → x ≠ 0 → mem x⁻¹

namespace Base
variable (F : Base K)

def vec (v : K × K) : Prop := F.mem v.1 ∧ F.mem v.2

theorem div {x y : K} (hx : F.mem x) (hy : F.mem y) (hn : y ≠ 0) :
    F.mem (x/y) := by
  rw [Field.div_eq_mul_inv]
  exact F.mul hx (F.inv hy hn)

theorem three : F.mem 3 := by
  have eq : (3 : K) = 1 + 1 + 1 := by grind only
  rw [eq]
  exact F.add (F.add F.one F.one) F.one

theorem dot_mem {x y : K × K} (hx : F.vec x) (hy : F.vec y) :
    F.mem (dot x y) := F.add (F.mul hx.1 hy.1) (F.mul hx.2 hy.2)

theorem det_mem {x y : K × K} (hx : F.vec x) (hy : F.vec y) :
    F.mem (det x y) := F.sub (F.mul hx.1 hy.2) (F.mul hx.2 hy.1)

theorem advance_mem {x y : K × K} {s : K}
    (hx : F.vec x) (hs : F.mem s) (hy : F.vec y) : F.vec (advance x s y) :=
  ⟨F.add hx.1 (F.mul hs hy.1), F.add hx.2 (F.mul hs hy.2)⟩

theorem inside_mem {q : K × K} {H : K} (hq : F.vec q)
    (hm : F.mem H) (hn : H ≠ 0) : F.vec (inside q H) :=
  ⟨F.div hq.1 hm hn, F.div hq.2 hm hn⟩

/-- An element outside a subfield cannot solve a nontrivial linear
relation with both coefficients in the subfield. -/
theorem separate {r x y : K} (hr : ¬ F.mem r)
    (hx : F.mem x) (hy : F.mem y) (h : x + r * y = 0) :
    x = 0 ∧ y = 0 := by
  by_cases hn : y = 0
  · exact ⟨by grind only, hn⟩
  have hmem := F.div (F.sub F.zero hx) hy hn
  have eq : (0 - x) / y = r := by
    rw [Field.div_eq_mul_inv]
    have inv := Field.mul_inv_cancel hn
    grind only
  rw [eq] at hmem
  exact False.elim (hr hmem)

/-- Cleared incidence is linear in E. Separating the two coefficients
recovers the zero directional determinant without invoking conjugation. -/
theorem incidence {W P H B E C L : K} (hW : F.mem W) (hP : F.mem P)
    (hH : F.mem H) (hB : F.mem B) (hC : F.mem C) (hL : F.mem L)
    (irr : ¬ F.mem E) (wp : W + P ≠ 0) (bn : B ≠ 0)
    (eq : (W + E) * H * C = (P - E) * B * L) : L = 0 := by
  have ⟨e₁,e₂⟩ := F.separate irr
    (F.sub (F.mul (F.mul hW hH) hC) (F.mul (F.mul hP hB) hL))
    (F.add (F.mul hH hC) (F.mul hB hL)) (by grind only)
  have h : (W+P)*(B*L) = 0 := by grind only
  exact (Field.of_mul_eq_zero ((Field.of_mul_eq_zero h).resolve_left wp)).resolve_left bn

end Base

/-- The upstream field contains the input to the last prism, its surface
slope, the screen gap, and the competing line's center and direction.
The typical application places the competing line over the smaller
rational phase field already contained in this field. -/
structure SliceData (F : Base K) (a b : Stage K) : Prop where
  p : F.vec a.p
  q : F.vec a.q
  u : F.vec a.u
  d : F.mem a.d
  otherCenter : F.vec b.c
  otherDir : F.vec b.w

/-- All the information about the first extension required to rule out
incidence is containment and the availability of H. -/
structure Extension (F L : Base K) (H : K) : Prop where
  up : ∀ {x}, F.mem x → L.mem x
  root : L.mem H

theorem Extension.vec {F L : Base K} {H : K} (ext : Extension F L H)
    {v : K × K} (hv : F.vec v) : L.vec v := ⟨ext.up hv.1, ext.up hv.2⟩

/-- Last-axis obstruction over a prescribed tower F ⊆ L ⊆ K, with
H in L outside F, and E outside L. No automorphism hypotheses. -/
theorem axisFromTower (a b : Stage K) (F L : Base K) (E : K)
    (va : a.Valid) (vb : b.Valid) (sd : SliceData F a b) (ext : Extension F L a.H)
    (hH : ¬ F.mem a.H) (hE : ¬ L.mem E)
    (dn : a.D ≠ 0) (bn : a.B ≠ 0) (nw : b.w.1 ≠ 0 ∨ b.w.2 ≠ 0)
    (hz : a.Z = a.H - (a.P - E) / a.D) (agree : a.y = b.y) :
    det a.q a.u = 0 := by
  have hq := F.det_mem sd.q sd.otherDir
  have hu := F.det_mem sd.u sd.otherDir
  have lmem := L.add (ext.up hq) (L.mul ext.root (ext.up hu))
  have rmem : L.vec a.r := L.inside_mem (ext.vec sd.q) ext.root va.hH
  have cmem : L.vec a.c :=
    L.advance_mem (ext.vec sd.p) (L.add L.three (ext.up sd.d)) rmem
  have bmem : L.mem a.B := L.div
    (L.sub (ext.up sd.d) (L.dot_mem (ext.vec sd.u) cmem))
    (L.sub L.one (L.dot_mem (ext.vec sd.u) rmem)) va.hden
  have dmem : L.mem a.D := ext.up (F.add F.one (F.dot_mem sd.u sd.u))
  have pmem : L.mem a.P := L.sub ext.root (ext.up (F.dot_mem sd.u sd.q))
  have wmem : L.mem a.W := L.sub (L.mul dmem ext.root) pmem
  have constMem := L.sub (ext.up (F.det_mem sd.otherCenter sd.otherDir))
    (L.det_mem cmem (ext.vec sd.otherDir))
  have wp : a.W + a.P ≠ 0 := by
    have h : a.W + a.P = a.D * a.H := by unfold Stage.W; grind only
    rw [h]
    intro prod
    exact va.hH ((Field.of_mul_eq_zero prod).resolve_left dn)
  obtain ⟨horizontal,vertical⟩ := a.cleared va E dn hz
  have pos : (a.W+E)*a.H*(det a.y b.w - det a.c b.w) =
      (a.P-E)*a.B*(det a.q b.w + a.H*det a.u b.w) := by
    have hx := congrArg (fun x => x * b.w.2) horizontal
    have hy := congrArg (fun y => y * b.w.1) vertical
    unfold det
    grind only
  rw [agree, b.incident vb] at pos
  have lzero := L.incidence wmem pmem ext.root bmem constMem lmem hE wp bn pos
  obtain ⟨qzero,uzero⟩ := F.separate hH hq hu lzero
  exact sharedDirection a.q a.u b.w nw qzero uzero

#print axioms axisFromTower

/-- Only the multiplicative law for orders of nonzero meromorphic
functions is required. The value assigned to zero plays no role. -/
structure OrderAt (F : Base K) where
  ord : K → Int
  prod : ∀ {x y}, F.mem x → F.mem y → x ≠ 0 → y ≠ 0 →
    ord (x*y) = ord x + ord y

namespace OrderAt
variable {F : Base K} (v : OrderAt F)

/-- A nonzero radicand having odd order at even a single place has
no square root in the base field. The order can be negative. -/
theorem excludes {r f : K} (eq : r*r = f) (nf : f ≠ 0)
    (odd : ∃ k : Int, v.ord f = 2*k + 1) : ¬ F.mem r := by
  intro hr
  have nr : r ≠ 0 := by
    intro h
    apply nf
    rw [← eq, h, Semiring.zero_mul]
  have h := v.prod hr hr nr nr
  rw [eq] at h
  obtain ⟨k,hk⟩ := odd
  omega

/-- A simple zero of one factor away from zeros and poles of the
other factors gives a simple zero of the product. -/
theorem simpleProduct {c x y : K} (hc : F.mem c) (hx : F.mem x) (hy : F.mem y)
    (nc : c ≠ 0) (nx : x ≠ 0) (ny : y ≠ 0)
    (vc : v.ord c = 0) (vx : v.ord x = 1) (vy : v.ord y = 0) :
    c*x*y ≠ 0 ∧ v.ord (c*x*y) = 1 := by
  have ncx : c*x ≠ 0 := fun h => nx ((Field.of_mul_eq_zero h).resolve_left nc)
  constructor
  · exact fun h => ny ((Field.of_mul_eq_zero h).resolve_left ncx)
  · rw [v.prod (F.mul hc hx) hy ncx ny, v.prod hc hx nc nx, vc, vx, vy]
    rfl

end OrderAt

/-- Optical radicands are computed over their respective lower fields.
Here N is the squared glass index. -/
structure SnellRoots (a : Stage K) (N E : K) : Prop where
  glass : a.H * a.H = N - dot a.q a.q
  exitRoot : E * E = a.P * a.P - a.D * (N - 1)
  axial : a.Z = a.H - (a.P - E) / a.D

/-- The actual two Snell radicands may be tested at different places. -/
theorem axisFromOddOrders (a b : Stage K) (F L : Base K) (N E : K)
    (va : a.Valid) (vb : b.Valid) (sd : SliceData F a b) (ext : Extension F L a.H)
    (roots : SnellRoots a N E) (v : OrderAt F) (w : OrderAt L)
    (oddH : ∃ k : Int, v.ord (N - dot a.q a.q) = 2*k+1)
    (oddE : ∃ k : Int, w.ord (a.P*a.P - a.D*(N-1)) = 2*k+1)
    (en : E ≠ 0) (dn : a.D ≠ 0) (bn : a.B ≠ 0)
    (nw : b.w.1 ≠ 0 ∨ b.w.2 ≠ 0) (agree : a.y = b.y) : det a.q a.u = 0 := by
  have nh : N - dot a.q a.q ≠ 0 := by
    rw [← roots.glass]
    exact fun h => va.hH ((Field.of_mul_eq_zero h).resolve_left va.hH)
  have ne : a.P*a.P - a.D*(N-1) ≠ 0 := by
    rw [← roots.exitRoot]
    exact fun h => en ((Field.of_mul_eq_zero h).resolve_left en)
  exact axisFromTower a b F L E va vb sd ext
    (v.excludes roots.glass nh oddH) (w.excludes roots.exitRoot ne oddE)
    dn bn nw roots.axial agree

#print axioms OrderAt.excludes
#print axioms axisFromOddOrders

end Wedge.Radicals

/-! Moving-slice factorization for the exit radical.
lean and TowerBridge.lean. -/
namespace Wedge.Radicals
open Lean.Grind Wedge.Terminal Wedge.LastAxis

variable {K : Type} [Field K]

/-- A split quadratic in the wedge magnitude, with W = q · e and
V = W² − (N − 1). The factors may live on a further cover. -/
structure SplitKick (A H N W V x y : K) : Prop where
  hh : H*H = N-A
  leading : V = W*W - (N-1)
  linear : V * (x+y) = 2*H*W
  constantTerm : V * (x*y) = 1-A

namespace SplitKick
variable {A H N W V x y : K}

theorem discriminant (s : SplitKick A H N W V x y) :
    (V*(x-y))*(V*(x-y)) = 4*(N-1)*(1-A+W*W) := by
  have h : (V*(x-y))*(V*(x-y)) =
      (V*(x+y))*(V*(x+y)) - 4*V*(V*(x*y)) := by grind only
  rw [h, s.linear, s.constantTerm, s.leading]
  have hh := s.hh
  grind only

/-- At least one root is outside the upstream field. In a field of
meromorphic functions containing all constants, that root is nonconstant. -/
theorem moving (s : SplitKick A H N W V x y) (F : Base K)
    (wv : F.mem W) (vv : F.mem V) (irr : ¬ F.mem H)
    (two : (2:K) ≠ 0) (wn : W ≠ 0) : ¬ F.mem x ∨ ¬ F.mem y := by
  by_cases hx : F.mem x
  · right
    intro hy
    have m : F.mem 2 := by
      have h : (2:K) = 1+1 := by grind only
      rw [h]
      exact F.add F.one F.one
    have coeff := F.sub F.zero (F.mul vv (F.add hx hy))
    have h := (F.separate irr coeff (F.mul m wv) (by
      rw [s.linear]
      grind only)).2
    exact wn ((Field.of_mul_eq_zero h).resolve_left two)
  · exact Or.inl hx

theorem factor (s : SplitKick A H N W V x y) (a : K) :
    (H-a*W)*(H-a*W) - (1+a*a)*(N-1) = V*(a-x)*(a-y) := by
  have h : V*(a-x)*(a-y) = V*a*a - V*(x+y)*a + V*(x*y) := by grind only
  rw [h, s.linear, s.constantTerm, s.leading]
  have hh := s.hh
  grind only

end SplitKick

/-- Relate the quadratic to the actual surface slope without assuming
that its angle was given by a trigonometric parametrization. -/
theorem exitFactor (a : Stage K) (N g : K) (e : K × K)
    (unit : dot e e = 1) (tilt : a.u = (g*e.1, g*e.2))
    {V x y : K} (s : SplitKick (dot a.q a.q) a.H N (dot e a.q) V x y) :
    a.P*a.P - a.D*(N-1) = V*(g-x)*(g-y) := by
  have pd : a.P = a.H - g * dot e a.q := by
    unfold Stage.P
    rw [tilt]
    simp only [dot]
    grind only
  have dd : a.D = 1 + g*g := by
    unfold Stage.D
    rw [tilt]
    simp only [dot] at unit ⊢
    grind only
  rw [pd, dd, s.factor g]

#print axioms SplitKick.discriminant
#print axioms SplitKick.moving
#print axioms exitFactor

/-- One place where the selected branch x attains the wedge level g
simply and the other factors are units. All nonzero tests concern the
functions, not their values at the place. -/
def SimpleLevel (L : Base K) (V g x y : K) : Prop :=
  ∃ v : OrderAt L, V ≠ 0 ∧ g-x ≠ 0 ∧ g-y ≠ 0 ∧
    v.ord V = 0 ∧ v.ord (g-x) = 1 ∧ v.ord (g-y) = 0

theorem SimpleLevel.product {L : Base K} {V g x y : K}
    (level : SimpleLevel L V g x y) (mv : L.mem V) (mg : L.mem g)
    (mx : L.mem x) (my : L.mem y) :
    ∃ v : OrderAt L, V*(g-x)*(g-y) ≠ 0 ∧ v.ord (V*(g-x)*(g-y)) = 1 := by
  obtain ⟨v,nv,nx,ny,ov,ox,oy⟩ := level
  exact ⟨v, v.simpleProduct mv (L.sub mg mx) (L.sub mg my) nv nx ny ov ox oy⟩

/-- Last-axis obstruction using simple levels on the upstream field
and a possibly larger splitting field L. The geometric existence of a
simple place for each nonconstant root is an explicit hypothesis. -/
theorem axisFromSimpleLevels (a b : Stage K) (F L : Base K) (N E : K)
    (va : a.Valid) (vb : b.Valid) (sd : SliceData F a b) (ext : Extension F L a.H)
    (roots : SnellRoots a N E) (v : OrderAt F)
    (simpleH : v.ord (N - dot a.q a.q) = 1)
    (e : K × K) (g V x y : K)
    (unit : dot e e = 1) (tilt : a.u = (g*e.1, g*e.2))
    (split : SplitKick (dot a.q a.q) a.H N (dot e a.q) V x y)
    (me : F.vec e) (mv : F.mem V) (mg : F.mem g) (mx : L.mem x) (my : L.mem y)
    (two : (2:K) ≠ 0) (wn : dot e a.q ≠ 0)
    (levelX : ¬ F.mem x → SimpleLevel L V g x y)
    (levelY : ¬ F.mem y → SimpleLevel L V g y x)
    (dn : a.D ≠ 0) (bn : a.B ≠ 0) (nw : b.w.1 ≠ 0 ∨ b.w.2 ≠ 0)
    (agree : a.y = b.y) : det a.q a.u = 0 := by
  have nh : N - dot a.q a.q ≠ 0 := by
    rw [← roots.glass]
    exact fun h => va.hH ((Field.of_mul_eq_zero h).resolve_left va.hH)
  have irr := v.excludes roots.glass nh ⟨0, by rw [simpleH]; rfl⟩
  have prod : ∃ w : OrderAt L, V*(g-x)*(g-y) ≠ 0 ∧ w.ord (V*(g-x)*(g-y)) = 1 := by
    cases split.moving F (F.dot_mem me sd.q) mv irr two wn with
    | inl hx => exact (levelX hx).product (ext.up mv) (ext.up mg) mx my
    | inr hy =>
      have h : V*(g-x)*(g-y) = V*(g-y)*(g-x) := by grind only
      rw [h]
      exact (levelY hy).product (ext.up mv) (ext.up mg) my mx
  obtain ⟨w,np,wp⟩ := prod
  have e2 := roots.exitRoot.trans (exitFactor a N g e unit tilt split)
  have irre := w.excludes e2 np ⟨0, by rw [wp]; rfl⟩
  exact axisFromTower a b F L E va vb sd ext irr irre dn bn nw roots.axial agree

#print axioms axisFromSimpleLevels

end Wedge.Radicals
