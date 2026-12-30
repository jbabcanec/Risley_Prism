import MixedFields

/-! Eliminate the first exit radical from a square in the quadratic
field. The resulting norm is another quadratic in the same rotor
projection. -/
noncomputable section
namespace Wedge.Mixed
open Wedge.Cover Wedge.Flow Wedge.Graph Wedge.LastAxis Wedge.Angular Wedge.Terminal
open Wedge.OpticalDescent Wedge.Radicals Wedge.Ordered Wedge.Impact Wedge.Spatial
local notation "Diff" => Wedge.EulerExponents.Derivation
set_option maxHeartbeats 2400000
set_option maxRecDepth 4500
variable {L : Type} [Field L]

variable {F : Base L} {R x y b : L}

def Quad (F : Base L) (R x : L) : Prop :=
  ∃ c e : L, F.mem c ∧ F.mem e ∧ x = c + R*e

theorem Quad.base (v : F.mem x) : Quad F R x := ⟨x,0,v,F.zero,by ring⟩

theorem Quad.root (F : Base L) (R : L) : Quad F R R := ⟨0,1,F.zero,F.one,by ring⟩

theorem Quad.plus (h : Quad F R x) (k : Quad F R y) : Quad F R (x+y) := by
  obtain ⟨c,e,hc,he,rfl⟩ := h
  obtain ⟨d,f,hd,hf,rfl⟩ := k
  exact ⟨_,_,F.add hc hd,F.add he hf,by ring⟩

theorem Quad.minus (h : Quad F R x) (k : Quad F R y) : Quad F R (x-y) := by
  obtain ⟨c,e,hc,he,rfl⟩ := h
  obtain ⟨d,f,hd,hf,rfl⟩ := k
  exact ⟨_,_,F.sub hc hd,F.sub he hf,by ring⟩

theorem Quad.times (h : Quad F R x) (v : F.mem b) : Quad F R (x*b) := by
  obtain ⟨c,e,hc,he,rfl⟩ := h
  exact ⟨_,_,F.mul hc v,F.mul he v,by ring⟩

theorem Quad.over (h : Quad F R x) (v : F.mem b) (nb : b ≠ 0) : Quad F R (x/b) := by
  rw [div_eq_mul_inv]
  exact h.times (F.inv v nb)

theorem norm_square {a k z h : L}
    (irr : ¬ F.mem R) (sq : F.mem (R*R)) (fa : F.mem a) (fk : F.mem k)
    (ax : z = a + R) (glass : h*h = z*z + k) (inQ : Quad F R h) :
    ∃ y : L, F.mem y ∧ y*y = (a*a - R*R + k)^2 + 4*k*(R*R) := by
  obtain ⟨c,e,hc,he,rfl⟩ := inQ
  have rel : (c*c + R*R*(e*e) - (a*a+R*R+k)) + R*(c*e+c*e-(a+a)) = 0 := by
    rw [ax] at glass
    linear_combination glass
  obtain ⟨p,q⟩ := F.separate irr
    (F.sub (F.add (F.mul hc hc) (F.mul sq (F.mul he he))) (F.add (F.add (F.mul fa fa) sq) fk))
    (F.sub (F.add (F.mul hc he) (F.mul hc he)) (F.add fa fa)) rel
  refine ⟨_,F.sub (F.mul hc hc) (F.mul sq (F.mul he he)),?_⟩
  linear_combination (c*c + R*R*(e*e) + (a*a+R*R+k))*p - R*R*(c*e+c*e+(a+a))*q

theorem norm_formula (H d k g W R : L) (sq : R*R = (H-W)*(H-W)-d*g) :
    (H*H+k)*(((d*H-(H-W))*(d*H-(H-W)) - R*R + d*d*k)^2 + 4*(d*d*k)*(R*R)) =
      d*d*((H*((2-d)*(H*H+k)-g) - 2*(H*H+k)*W)^2 + k*(d*(H*H+k)-g)^2) := by
  rw [sq]
  ring

#print axioms Quad.base
#print axioms Quad.root
#print axioms Quad.plus
#print axioms Quad.minus
#print axioms Quad.times
#print axioms Quad.over
#print axioms norm_square
#print axioms norm_formula
end Wedge.Mixed
