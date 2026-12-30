import TangentTransfer
import CoverDescent

/-! Physical readout under extension of the field receiving a faithful
generic chart. Two charts are compared only when all 34 screen
coordinates coincide. -/
noncomputable section
namespace Wedge.Paired
open Wedge.Graph Wedge.Tangent Wedge.OpticalDescent Wedge.Specialization
set_option maxHeartbeats 1700000
set_option maxRecDepth 4500

def Comparison : Prop :=
  ∀ {K : Type} [Field K] [Algebra ℂ K] [CharZero K] [IsAlgClosed K]
    {ψ χ : ChartMap K}, Specialization.Faithful ψ → Specialization.Faithful χ →
    Together ψ χ → ∀ k : Fin 17, k.val < 2 → ∀ i : Tag,
      value (tickK ψ k) i = value (tickK χ k) i

variable {K E : Type} [Field K] [Field E] [Algebra ℂ K] [Algebra ℂ E]
  {ψ : ChartMap K}

theorem faithful_extend (faith : Specialization.Faithful ψ) (u : K →ₐ[ℂ] E) :
    Specialization.Faithful (u.comp ψ) := by
  intro f a z
  apply faith f a
  exact u.injective (z.trans (map_zero u).symm)

theorem readout_extend (ψ : ChartMap K) (u : K →ₐ[ℂ] E) (k : Fin 17) (i : Tag) :
    u (value (tickK ψ k) i) = value (tickK (u.comp ψ) k) i := by
  rw [map_value]
  rfl

theorem spots_agree (ψ : ChartMap K) (u v : K →ₐ[ℂ] E)
    (fixed : ∀ z : observations ψ, u z.val = v z.val) :
    Together (u.comp ψ) (v.comp ψ) := by
  intro i
  exact fixed ⟨ψ (coord (.spot i)),IntermediateField.subset_adjoin ℂ _
    (Set.mem_range_self i)⟩

#print axioms faithful_extend
#print axioms readout_extend
#print axioms spots_agree
end Wedge.Paired
