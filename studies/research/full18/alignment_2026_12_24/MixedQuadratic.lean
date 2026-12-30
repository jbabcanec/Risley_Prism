import MixedNorm

/-! A nonsquare generates a field of elements affine in its root.
This representation permits one further separation argument. -/
noncomputable section
namespace Wedge.Mixed
open Wedge.Cover Wedge.Flow Wedge.Graph Wedge.LastAxis Wedge.Angular Wedge.Terminal
open Wedge.OpticalDescent Wedge.Radicals Wedge.Ordered Wedge.Impact Wedge.Spatial
local notation "Diff" => Wedge.EulerExponents.Derivation
set_option maxHeartbeats 2400000
set_option maxRecDepth 4500
variable {L : Type} [Field L]

variable {F : Base L} {R x y : L}

theorem Quad.product (sq : F.mem (R*R)) (f : Quad F R x) (g : Quad F R y) :
    Quad F R (x*y) := by
  obtain ⟨a,b,fa,fb,rfl⟩ := f
  obtain ⟨c,d,fc,fd,rfl⟩ := g
  exact ⟨_,_,F.add (F.mul fa fc) (F.mul sq (F.mul fb fd)),
    F.add (F.mul fa fd) (F.mul fb fc),by ring⟩

theorem Quad.inverse (sq : F.mem (R*R)) (irr : ¬ F.mem R) (f : Quad F R x) (nz : x ≠ 0) :
    Quad F R x⁻¹ := by
  obtain ⟨a,b,fa,fb,rfl⟩ := f
  have d := F.sub (F.mul fa fa) (F.mul sq (F.mul fb fb))
  have e : (a+R*b)*(a-R*b) = a*a - R*R*(b*b) := by ring
  have nd : a*a - R*R*(b*b) ≠ 0 := by
    rw [← e]
    apply mul_ne_zero nz
    intro h
    obtain ⟨p,q⟩ := F.separate irr fa (F.sub F.zero fb) (by linear_combination h)
    rw [zero_sub] at q
    exact nz (by rw [p,neg_eq_zero.mp q,mul_zero,add_zero])
  have den := ((Quad.base fa).minus ((Quad.root F R).times fb)).over d nd
  have k : (a-R*b)/(a*a - R*R*(b*b)) = (a+R*b)⁻¹ := by
    apply (div_eq_iff nd).mpr
    rw [← e,← mul_assoc,inv_mul_cancel₀ nz,one_mul]
  rwa [k] at den

def quadratic (F : Base L) (R : L) (sq : F.mem (R*R)) (irr : ¬ F.mem R) : Base L where
  mem := Quad F R
  zero := Quad.base F.zero
  one := Quad.base F.one
  add := Quad.plus
  sub := Quad.minus
  mul := Quad.product sq
  inv := Quad.inverse sq irr

theorem constant_axial {C F : Base L} {b : Stage L}
    (v : C.mem (dot b.u b.u)) (n : C.mem (indexSq b)) (z : C.mem b.Z)
    (up : ∀ {x}, C.mem x → F.mem x) (q : F.vec b.q) (u : F.vec b.u)
    (h : ¬ F.mem b.H) (unit : unitOut b) (nv : dot b.u b.u ≠ 1) :
    C.mem (dot b.q b.q) := by
  let t := dot b.u b.q
  let w := dot b.u b.u
  let A := dot b.q b.q
  let N := indexSq b
  let Z := b.Z
  have e : (A + (N-A+Z*Z)*w - (Z+Z)*t + Z*Z - 1) +
      b.H*(t+t-(Z+Z)*w) = 0 := by
    unfold t w A N Z
    simp only [indexSq,unitOut,dot,out,advance] at unit ⊢
    linear_combination unit
  have ft := F.dot_mem u q
  have fa := F.dot_mem q q
  have zz := up z
  obtain ⟨p,r⟩ := F.separate h
    (F.sub (F.add (F.sub (F.add fa (F.mul (F.add (F.sub (up n) fa) (F.mul zz zz)) (up v)))
      (F.mul (F.add zz zz) ft)) (F.mul zz zz)) F.one)
    (F.sub (F.add ft ft) (F.mul (F.add zz zz) (up v))) e
  have nz : 1-w ≠ 0 := sub_ne_zero.mpr (Ne.symm nv)
  have eq : A = (1-N*w-Z*Z*(1-w))/(1-w) := by
    apply (eq_div_iff nz).mpr
    linear_combination p + Z*r
  change C.mem A
  rw [eq]
  exact C.div (C.sub (C.sub C.one (C.mul n v)) (C.mul (C.mul z z) (C.sub C.one v)))
    (C.sub C.one v) nz

#print axioms Quad.product
#print axioms Quad.inverse
#print axioms constant_axial
end Wedge.Mixed
