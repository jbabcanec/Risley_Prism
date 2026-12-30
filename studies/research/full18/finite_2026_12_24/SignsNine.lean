import SignsFibers
import SignsRegular

/-! Generic finiteness for arbitrary distinct first-nine times. The
exceptional record set and its admissible preimage have Hausdorff
dimension at most 17. Neither depends on the chosen rate cap. -/

noncomputable section
namespace Wedge.Local
open Set Filter Topology Wedge.Formula Wedge.Tame
open Wedge.Tenth Wedge.AnalyticOptics Wedge.AnalyticOptics.Record
set_option maxHeartbeats 2200000
set_option maxRecDepth 4000

open Wedge.Publication Wedge.Dimension Wedge.Arbitrary Wedge.Fold Wedge.Specialization

variable {τ : Times}

theorem first_nine_finite (iso : trialIso) (d : Function.Injective τ) :
    ∃ D : Set (Fin 9 → Plane), dimH D ≤ 17 ∧
      dimH (eligible τ ∩ trace τ ⁻¹' D) ≤ 17 ∧
      ∀ z ∉ D, ∀ B : ℝ, {y ∈ box B ∩ domain τ | trace τ y = z}.Finite := by
  have w := Wedge.Fold.Physical.resolved_rank τ d
  let D := trace τ '' irregularNine τ
  have small : dimH D ≤ 17 :=
    (record_image (fun _ hx => hx.1.1)).trans (irregular_dimension w)
  refine ⟨D,small,?_,?_⟩
  · apply le_trans (dimH_mono ?_) (meets_dimension w)
    rintro x ⟨hx,y,hy,e⟩
    exact ⟨hx,y,hy,congrArg coord e⟩
  intro z free B
  by_cases m : ∃ x : Parameters, trace τ x = z
  · obtain ⟨x,rfl⟩ := m
    apply bounded_regular_fiber iso (τ := τ) (x := x) (B := B)
    intro y hy
    have idx : indicesAtLeastOne y := fun i => (hy.1.1.2.2.2.1 i).1
    exact Classical.byContradiction fun n => free ⟨y,⟨⟨hy.1.2,idx⟩,n⟩,hy.2⟩
  exact finite_empty.subset fun y hy => False.elim (m ⟨y,hy.2⟩)

#print axioms first_nine_finite
end Wedge.Local
