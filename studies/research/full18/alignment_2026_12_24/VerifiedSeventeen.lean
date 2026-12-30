import OrderedComparison
import PairedSeventeen
import TimesTen

/-! The ordered seventeen-position theorem and the tenth-time consequence
for an open dense set of first-nine schedules. -/
noncomputable section
namespace Wedge.Verified
open Wedge.Specialization Wedge.Witness Wedge.Graph
open Wedge.Readout Wedge.Identification Wedge.Flow
open Wedge.AnalyticOptics Wedge.AnalyticOptics.Record Wedge.Candidates
open Wedge.Sampling Wedge.Tenth
set_option maxHeartbeats 2300000
set_option maxRecDepth 4500

theorem seventeen {s : ℝ} (hs : 0 < s) :
    ∃ q : MvPolynomial (Fin 34) ℂ,
      let G := {x ∈ allowedAt s |
        atRecord (Specialization.output scanner) q (Sampling.scale (20/s) x) ≠ 0}
      IsOpen G ∧ allowedAt s ⊆ closure G ∧
      ∀ x ∈ G, Range s x → (∀ i, 0 < ((unpack x).rotor i).wedge) →
        ∀ y ∈ domain (clock s 17), Range s y →
        trace (clock s 17) x = trace (clock s 17) y → x = y :=
  Paired.seventeen Tangent.comparison hs

open Set Wedge.Dimension

theorem dimension_gap {s : ℝ} (hs : 0 < s) :
    dimH (trace (clock s 17) '' admissible s) = 18 ∧
    dimH (duplicate s) ≤ 17 ∧ dimH (ambiguous s) ≤ 17 :=
  Paired.dimension_gap Tangent.comparison hs

open Wedge.Arbitrary

theorem generic_ten :
    ∃ A : Set Times, IsOpen A ∧ Dense A ∧ ∀ τ ∈ A, TenIdentifies τ :=
  Arbitrary.generic_ten Tangent.identification

theorem uniform_ten {s : ℝ} (hs : 0 < s) : TenIdentifies (clock s 9) := by
  refine ⟨_,fewTimes Tangent.identification _ (countableRivals hs),?_⟩
  intro t ht
  rw [failures_eq locally_unrestricted] at ht
  have small : IsMeagre (exceptions unrestricted (clock s 9) t) :=
    Classical.byContradiction ht
  refine ⟨_,small,?_⟩
  intro x hx ok dx vx y hy dy vy e v
  by_contra ne
  exact ok ⟨y,⟨hx,hy,ne,dx,dy,e⟩,vx,vy,v⟩

#print axioms seventeen
#print axioms dimension_gap
#print axioms generic_ten
#print axioms uniform_ten
end Wedge.Verified
