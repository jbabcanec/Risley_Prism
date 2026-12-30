import PolyPrepared
import FactorInduction
import SignsNine
import SignsSlice
import TheoremTwo

/-! Finiteness follows from local preparation of just one analytic
equation at a time. No decomposition of the incidence set is required. -/
noncomputable section
namespace Wedge.Local
open Set Filter Topology Wedge.Formula Wedge.Tame
open Wedge.Tenth Wedge.AnalyticOptics Wedge.AnalyticOptics.Record
open Wedge.Publication Wedge.Dimension Wedge.Arbitrary Wedge.Fold Wedge.Specialization
set_option maxHeartbeats 2500000
set_option maxRecDepth 5000

theorem from_preparation (h : Preparation) : trialIso :=
  associate_iso (coordinate (prepared_of_preparation h))

theorem bounded_failures (iso : trialIso) {τ : Times} (d : Function.Injective τ)
    (B a b : ℝ) : (Icc a b ∩ failures (box B) τ).Finite := by
  have fin := finite_of_isolates iso (incidence_bounded B a b τ) (incidence_test B a b τ)
  exact fin.subset (bad_constant Tangent.identification (Physical.resolved_rank τ d)
    (box_locallyClosed B) (box_sub B) (Icc a b))

theorem finite_design (iso : trialIso) {B : ℝ} (hB : 0 < B)
    {τ : Times} (d : Function.Injective τ) (a b : ℝ) :
    ∃ T : Set ℝ, T.Finite ∧ T ⊆ Icc a b ∧ ∀ t ∈ Icc a b, t ∉ T → Good B τ t :=
  ⟨_,bounded_failures iso d B a b,inter_subset_left,
    fun _ mem out => ten_gap d hB (fun bad => out ⟨mem,bad⟩)⟩

#print axioms from_preparation
#print axioms bounded_failures
#print axioms finite_design
end Wedge.Local
