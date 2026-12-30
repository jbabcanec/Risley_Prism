import ArbitraryInterior
import ArbitrarySeventeen

/-! For any positive sampling rate, the admissible record set has
Hausdorff dimension eighteen. Assuming optical alignment, the set of
records with two different realizations has dimension at most seventeen. -/
noncomputable section
namespace Wedge.Dimension
open Set Wedge.AnalyticOptics Wedge.AnalyticOptics.Record
open Wedge.Flow Wedge.Sampling
set_option maxHeartbeats 1900000
set_option maxRecDepth 4000

def duplicate (s : ℝ) : Set (Fin 17 → Plane) :=
  {z | ∃ x ∈ admissible s, ∃ y ∈ admissible s, x ≠ y ∧
    trace (clock s 17) x = z ∧ trace (clock s 17) y = z}

theorem record_dimension {s : ℝ} (hs : 0 < s) :
    dimH (trace (clock s 17) '' admissible s) = 18 := by
  let A := {x ∈ allowedAt s | Flow.Range s x}
  have low : dimH (trace (clock s 17) '' A) = 18 :=
    full_records hs (fun _ h => h.1) (core_nonempty hs)
  have sub : A ⊆ admissible s := fun _ h => ⟨h.1.1,h.2⟩
  apply le_antisymm
  · apply (record_image (τ := clock s 17) (S := admissible s) (fun _ h => h.1)).trans
    apply (dimH_mono (subset_univ _)).trans
    rw [Real.dimH_univ_eq_finrank]
    norm_num [Parameters]
  · rw [← low]
    exact dimH_mono (image_mono sub)

theorem duplicate_dimension (solve : Alignment) {s : ℝ} (hs : 0 < s) :
    dimH (duplicate s) ≤ 17 := by
  apply le_trans (dimH_mono ?_) (ambiguous_records solve hs)
  rintro z ⟨x,hx,y,hy,ne,ex,ey⟩
  exact ⟨x,⟨hx,y,hy,ne,ex.trans ey.symm⟩,ex⟩

theorem dimension_gap (solve : Alignment) {s : ℝ} (hs : 0 < s) :
    dimH (trace (clock s 17) '' admissible s) = 18 ∧
    dimH (duplicate s) ≤ 17 ∧ dimH (ambiguous s) ≤ 17 :=
  ⟨record_dimension hs,duplicate_dimension solve hs,ambiguous_dimension solve hs⟩

#print axioms record_dimension
#print axioms duplicate_dimension
#print axioms dimension_gap
end Wedge.Dimension
