import TangentRaw
noncomputable section
namespace Wedge.Tangent
open Wedge.Graph Wedge.NativeRank Wedge.Witness Wedge.AnalyticOptics Wedge.Terminal
open Wedge.Mixed Wedge.Angular Wedge.LastAxis Wedge.OpticalDescent
local notation "Diff" => Wedge.EulerExponents.Derivation
set_option maxHeartbeats 2000000
set_option maxRecDepth 6000
variable {K : Type} [Field K] [Algebra ℂ K] {ψ χ : ChartMap K}

theorem independent_aux {ι : Type} [Fintype ι] [CharZero K]
    (x : ι → K) (D : ι → Diff K)
    (zero : ∀ i z, (D i).D (algebraMap ℂ K z) = 0)
    (fix : ∀ i j, j ≠ i → (D i).D (x j) = 0)
    (ne : ∀ i, (D i).D (x i) ≠ 0) : AlgebraicIndependent ℂ x := by
  classical
  cases isEmpty_or_nonempty ι with
  | inl h => exact algebraicIndependent_empty_type
  | inr h =>
    let i : ι := h.some
    apply (AlgebraicIndependent.iff_transcendental_adjoin_image i).mpr
    constructor
    · exact independent_aux (fun j : ↥({i}ᶜ : Set ι) => x j.val)
        (fun j => D j.val) (fun j => zero j.val)
        (fun j k n => fix j.val k.val fun e => n (Subtype.ext e)) (fun j => ne j.val)
    · rw [Set.image_eq_range]
      intro a
      apply ne i
      exact fixed_alg _ (generated _ (zero i) (s:=fun j : ↥({i}ᶜ : Set ι) => x j.val)
        (fun j => fix i j.val j.property)) (IntermediateField.isAlgebraic_adjoin_iff.mpr a)
termination_by Fintype.card ι
decreasing_by
  classical
  exact Fintype.card_subtype_lt (x := i) (by simp)

theorem independent [CharZero K] (h : Specialization.Faithful ψ) :
    AlgebraicIndependent ℂ (raw ψ) := by
  obtain ⟨b⟩ := frame h
  exact independent_aux _ (fun i => b.D (index i)) (fun i => b.scalar _)
    (fun _ _ n => b.raw_fixed _ _ (index_inj.ne n)) (b.raw_motion h)

#print axioms independent_aux
#print axioms independent
end Wedge.Tangent
