import TimesTameDimension
import TimesTameRecords
import TenOptimal

/-! The dimension gap for ten exposures. The countable exceptional
set works simultaneously for every positive rate cap. A separate
finite version isolates the geometric parametrization hypothesis. -/
noncomputable section
namespace Wedge.Tame
open Set Filter Topology TopologicalSpace Wedge.AnalyticOptics Wedge.AnalyticOptics.Record
open Wedge.Tenth Wedge.Arbitrary Wedge.Fold Wedge.GlobalReduction
set_option maxHeartbeats 2200000
set_option maxRecDepth 5000
variable {τ : Times} {P : Set Parameters}

open Wedge.Publication Wedge.Dimension Wedge.Specialization
variable {B : ℝ} {I : Set ℝ} {t : ℝ}
open Wedge.Fold.Physical

theorem ten_gap (d : Function.Injective τ) (hB : 0 < B)
    (good : t ∉ failures (box B) τ) :
    identifies B (tenth τ t) ∧
    dimH (trace (tenth τ t) '' scanSet B τ t) = 18 ∧
    dimH (duplicateTen B τ t) ≤ 17 ∧ dimH (ambiguousTen B τ t) ≤ 17 := by
  have w := resolved_rank τ d
  exact ⟨table_identifies good,ten_records w hB t,duplicate_bound w good,ambiguity_bound w good⟩

theorem ten_countable (d : Function.Injective τ) :
    ∃ T : Set ℝ, T.Countable ∧ ∀ t ∉ T, ∀ B > 0,
      identifies B (tenth τ t) ∧
      dimH (trace (tenth τ t) '' scanSet B τ t) = 18 ∧
      dimH (duplicateTen B τ t) ≤ 17 ∧ dimH (ambiguousTen B τ t) ≤ 17 := by
  have w := resolved_rank τ d
  have few := fewTimes Tangent.identification τ (countable_rivals w (fun _ h => h.2.1))
  refine ⟨_,few,?_⟩
  intro t ht B hB
  apply ten_gap d hB
  intro bad
  have sub : exceptions (box B) τ t ⊆ exceptions unrestricted τ t := by
    rintro x ⟨y,r,k⟩
    exact ⟨y,⟨box_sub B r.1,box_sub B r.2.1,r.2.2⟩,k⟩
  exact ht ((show (interior (exceptions (box B) τ t)).Nonempty from bad).mono
    (interior_mono sub))

theorem ten_finite (d : Function.Injective τ) (hB : 0 < B)
    (charts : Parametrized (incidence (box B) τ I)) :
    ∃ T : Set ℝ, T.Finite ∧ T ⊆ I ∧ ∀ t ∈ I, t ∉ T →
      identifies B (tenth τ t) ∧
      dimH (trace (tenth τ t) '' scanSet B τ t) = 18 ∧
      dimH (duplicateTen B τ t) ≤ 17 ∧ dimH (ambiguousTen B τ t) ≤ 17 :=
  ⟨_,table_finite (resolved_rank τ d) charts,inter_subset_left,
    fun _ m h => ten_gap d hB (fun bad => h ⟨m,bad⟩)⟩

#print axioms ten_gap
#print axioms ten_countable
#print axioms ten_finite
end Wedge.Tame
