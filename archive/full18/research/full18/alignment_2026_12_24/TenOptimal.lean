import TenLower
import LowerResolved
import ArbitraryRivalDimension

/-! Sharp count of exposures and the all-schedules nine-position
result. The exceptional set of tenth times here is countable. -/
noncomputable section
namespace Wedge.Publication
open Set Filter Topology Wedge.Specialization Wedge.Witness Wedge.Graph
open Wedge.Readout Wedge.Identification Wedge.Flow Wedge.Dimension
open Wedge.AnalyticOptics Wedge.AnalyticOptics.Record Wedge.Candidates
open Wedge.Sampling Wedge.Tenth
set_option maxHeartbeats 3000000
set_option maxRecDepth 5000
open Wedge.Fold Wedge.Fold.Physical Wedge.Arbitrary

theorem nine_positions {B : ℝ} (hB : 0 < B) {τ : Times} (d : Function.Injective τ) :
    (∃ G : Set Parameters, IsOpen G ∧ G ⊆ openNine τ ∧ openNine τ ⊆ closure G ∧
      ∀ x ∈ G, ∃ U : Set Parameters, IsOpen U ∧ x ∈ U ∧ U ⊆ domain τ ∧
        InjOn (trace τ) U) ∧
    RegularMultiple τ (box B) ∧
    dimH (singular τ) ≤ 17 ∧ dimH (trace τ '' singular τ) ≤ 17 ∧
    dimH {x ∈ eligible τ | ¬ {y ∈ eligible τ | trace τ y = trace τ x}.Countable} ≤ 17 := by
  have w := resolved_rank τ d
  exact ⟨local_nine w,double_regular (resolved_nine hB τ d),
    singular_dimension w,singular_records w,rivals_dimension w⟩

theorem tenth_times {τ : Times} (d : Function.Injective τ) :
    ∃ T : Set ℝ, T.Countable ∧ ∀ t ∉ T, ∀ B : ℝ, identifies B (tenth τ t) :=
  upper (resolved_ten Tangent.identification τ d)

/-- One schedule of ten works simultaneously for all rate caps.
Every shorter schedule fails at every positive cap. -/
theorem ten_optimal :
    (∃ τ : Fin 10 → ℝ, ∀ B : ℝ, identifies B τ) ∧
    (∀ m ≤ 9, ∀ τ : Fin m → ℝ, ∀ B > 0, ¬ identifies B τ) :=
  ⟨ten_suffice,fun _ hm τ _ hB => insufficient (resolved_lower τ hm hB)⟩

theorem minimum {B : ℝ} (hB : 0 < B) :
    IsLeast {m : ℕ | ∃ τ : Fin m → ℝ, identifies B τ} 10 := by
  obtain ⟨⟨τ,works⟩,short⟩ := ten_optimal
  refine ⟨⟨τ,works B⟩,?_⟩
  rintro m ⟨σ,hσ⟩
  by_contra small
  exact short m (by omega) σ B hB hσ

#print axioms nine_positions
#print axioms tenth_times
#print axioms ten_optimal
#print axioms minimum
end Wedge.Publication
