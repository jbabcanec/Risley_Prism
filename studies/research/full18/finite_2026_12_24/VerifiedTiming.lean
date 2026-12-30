import FiniteCore
import SeriesPreparation

/-! Theorem 2 with a finite exceptional set on each bounded interval.
The time is chosen before the scanner. The final two results separately
control generic first-nine fibers and the reverse order of quantifiers. -/
noncomputable section
namespace Wedge.Publication
open Set Filter Topology Wedge.AnalyticOptics Wedge.AnalyticOptics.Record
open Wedge.Tame Wedge.Tenth Wedge.Specialization Wedge.Fold Wedge.Arbitrary
open Wedge.Dimension Wedge.Local
set_option maxHeartbeats 2600000
set_option maxRecDepth 5000

theorem trial_isolation : trialIso := from_preparation Wedge.Prepare.preparation

theorem exceptional_times_finite {τ : Times} (d : Function.Injective τ) (B a b : ℝ) :
    (Icc a b ∩ failures (box B) τ).Finite :=
  bounded_failures trial_isolation d B a b

/-- For every fixed positive cap and every choice of nine distinct times,
one finite set excludes all bad tenth times in the given closed interval.
Each remaining design has the full dimension gap. -/
theorem theorem_two {B : ℝ} (hB : 0 < B) {τ : Times} (d : Function.Injective τ) (a b : ℝ) :
    IsLeast {m : ℕ | ∃ σ : Fin m → ℝ, identifies B σ} 10 ∧
    NineResult B τ ∧
    ∃ T : Set ℝ, T.Finite ∧ T ⊆ Icc a b ∧
      ∀ t ∈ Icc a b, t ∉ T → Good B τ t :=
  ⟨minimum hB, (sharp hB d).2.1, finite_design trial_isolation hB d a b⟩

theorem generic_nine_fibers {τ : Times} (d : Function.Injective τ) :
    ∃ D : Set (Fin 9 → Plane), dimH D ≤ 17 ∧
      dimH (eligible τ ∩ trace τ ⁻¹' D) ≤ 17 ∧
      ∀ z ∉ D, ∀ B : ℝ, {y ∈ box B ∩ domain τ | trace τ y = z}.Finite :=
  first_nine_finite trial_isolation d

theorem fixed_scanner_times {τ : Times} (d : Function.Injective τ) :
    ∃ S : Set Parameters, IsMeagre S ∧ ∀ x ∉ S, ∀ B a b : ℝ,
      {t ∈ Icc a b | x ∈ exceptions (box B) τ t}.Finite :=
  scanner_then_times trial_isolation d

#print axioms trial_isolation
#print axioms exceptional_times_finite
#print axioms theorem_two
#print axioms generic_nine_fibers
#print axioms fixed_scanner_times
end Wedge.Publication
