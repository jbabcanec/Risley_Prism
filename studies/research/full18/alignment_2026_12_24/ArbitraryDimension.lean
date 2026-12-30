import ArbitraryHyperplane
import ArbitraryOrder

/-! Hausdorff codimension of the zero locus of a nonzero analytic
function on the eighteen-parameter chart. The separate strata allow
unbounded orders of vanishing. -/
noncomputable section
namespace Wedge.Dimension
open Set Filter Topology Wedge.AnalyticOptics.Record
set_option maxHeartbeats 2400000
set_option maxRecDepth 4000
variable {f : Parameters → ℝ} {U : Set Parameters}

def stratum (f : Parameters → ℝ) (U : Set Parameters) (n : ℕ) :=
  {x ∈ U | iteratedFDeriv ℝ n f x = 0 ∧ iteratedFDeriv ℝ (n+1) f x ≠ 0}

theorem stratum_bound (a : AnalyticOnNhd ℝ f U) (n : ℕ) :
    dimH (stratum f U n) ≤ 17 := by
  by_contra! gt
  obtain ⟨x,⟨hx,_,nz⟩,large⟩ := exists_mem_nhdsWithin_lt_dimH_of_lt_dimH gt
  have witness : ∃ v : Fin (n+1) → Parameters, iteratedFDeriv ℝ (n+1) f x v ≠ 0 := by
    by_contra! h
    exact nz (ContinuousMultilinearMap.ext h)
  obtain ⟨v,hv⟩ := witness
  let g := iteratedFDeriv ℝ n f
  let ev := ContinuousMultilinearMap.apply ℝ (fun _ : Fin n => Parameters) ℝ (Fin.tail v)
  have d := ev.hasStrictFDerivAt.comp x ((a.iteratedFDeriv n x hx).hasStrictFDerivAt)
  rw [iteratedFDeriv_succ_apply_left] at hv
  have zero (y : Parameters) (hy : y ∈ stratum f U n) : ev (g y) = 0 := by
    unfold g
    rw [hy.2.1,map_zero]
  obtain ⟨T,near,small⟩ := local_bound d (v 0) hv zero
  exact (large T near).not_ge small

theorem analytic_zeros (a : AnalyticOnNhd ℝ f U) (conn : IsPreconnected U)
    (nz : ∃ z ∈ U, f z ≠ 0) :
    dimH {x ∈ U | f x = 0} ≤ 17 := by
  have sub : {x ∈ U | f x = 0} ⊆ ⋃ n, stratum f U n := by
    rintro x ⟨hx,fx⟩
    obtain ⟨n,e,ne⟩ := finite_order a conn nz hx fx
    exact mem_iUnion.mpr ⟨n,hx,e,ne⟩
  apply (dimH_mono sub).trans
  rw [dimH_iUnion]
  exact iSup_le (stratum_bound a)

#print axioms stratum_bound
#print axioms analytic_zeros
end Wedge.Dimension
