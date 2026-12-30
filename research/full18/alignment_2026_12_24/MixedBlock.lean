import MixedFields

/-! Full one-direction data give rational velocities, including
vanishing velocities and either sign. -/
noncomputable section
namespace Wedge.Mixed
open Wedge.Cover Wedge.Flow Wedge.Graph Wedge.LastAxis Wedge.Angular Wedge.Terminal
open Wedge.OpticalDescent Wedge.Radicals Wedge.Ordered Wedge.Impact Wedge.Spatial
local notation "Diff" => Wedge.EulerExponents.Derivation
set_option maxHeartbeats 2400000
set_option maxRecDepth 4500
variable {L : Type} [Field L]

open scoped IntermediateField
open Wedge.EulerExponents

structure Block (δ : Diff L) (I : L) (X Y : Tick L) (j : Fin 3) : Prop where
  first : Static δ X
  second : Static δ Y
  source : ∀ i, δ.D (phase I (stage X i).u) = if i = j then phase I (stage X i).u else 0
  target : ∀ i, ∃ r : L, δ.D r = 0 ∧ δ.D (phase I (stage Y i).u) = r * phase I (stage Y i).u
  alg : ∀ i, IsAlgebraic (constantsOf δ)⟮phase I (stage X j).u⟯ (phase I (stage Y i).u)

variable {δ : Diff L} {I : L} {X Y : Tick L} {j : Fin 3}

theorem Block.action (h : Block δ I X Y j) : Action δ I X Y j :=
  ⟨h.first,h.second,h.source,h.target j⟩

variable [CharZero L]

theorem Block.velocity (h : Block δ I X Y j) (hi : I*I = -1)
    (gx : StageGeneric (stage X j)) (i : Fin 3) (gy : StageGeneric (stage Y i)) :
    ∃ r : L, RationalExponent r ∧ δ.D (phase I (stage Y i).u) = r * phase I (stage Y i).u := by
  obtain ⟨r,dr,dy⟩ := h.target i
  have fixed (v : constantsOf δ) : δ.D (algebraMap (constantsOf δ) L v) = 0 := v.property
  exact ⟨r,SliceAlgebra.fromAlgebraic δ fixed (phase_ne hi gx.u2) (phase_ne hi gy.u2) dr
    (by rw [h.source j,if_pos rfl]) dy (h.alg i),dy⟩

/-- Positive order on the selected moving face and signed orders on
the other two phases. Squaring the common denominator works uniformly
for both signs. -/
theorem common_orders {r s : L} (nr : r ≠ 0) (rr : RationalExponent r)
    (rs : RationalExponent s) :
    ∃ (m : ℕ) (n k : ℤ), 0 < m ∧ (n:L)*r = m ∧ (k:L)*r = s*m := by
  obtain ⟨p,q,_,nq,rfl⟩ := rr
  obtain ⟨u,v,nv,nv',rfl⟩ := rs
  have np : p ≠ 0 := by
    intro e
    rw [e,Int.cast_zero,zero_div] at nr
    exact nr rfl
  have pos := sq_pos_of_ne_zero (mul_ne_zero np nv)
  let m := ((p*v)^2).toNat
  have hm : (m:ℤ) = (p*v)^2 := Int.toNat_of_nonneg pos.le
  have cm : (m:L) = ((p:L)*v)^2 := by
    rw [← Int.cast_natCast,hm,Int.cast_pow,Int.cast_mul]
  refine ⟨m,p*q*v*v,p*q*v*u,by omega,?_,?_⟩ <;>
    simp only [Int.cast_mul,cm] <;> field_simp

#print axioms Block.action
#print axioms Block.velocity
#print axioms common_orders
end Wedge.Mixed
