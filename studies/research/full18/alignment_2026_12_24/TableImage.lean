import TableTwo
noncomputable section
namespace Wedge.Publication
open Set Filter Topology Wedge.Specialization Wedge.Witness Wedge.Graph
open Wedge.Readout Wedge.Identification Wedge.Flow Wedge.Dimension
open Wedge.AnalyticOptics Wedge.AnalyticOptics.Record Wedge.Candidates
open Wedge.Sampling Wedge.Tenth
set_option maxHeartbeats 3000000
set_option maxRecDepth 5000

theorem core_inside {s : ℝ} (hs : 0 < s) : (interior (core s ∩ allowedAt s)).Nonempty := by
  let r := min (7*s/40) (Real.pi/10)
  have rp : 0 < r := lt_min (by positivity) (by positivity)
  have oa : IsOpen (allowedAt s) := by
    have e : allowedAt s = Sampling.scale (20/s) ⁻¹' allowed := by
      ext x
      exact allowed_iff s x
    rw [e]
    exact allowed_open.preimage (scale_continuous _)
  have c : Continuous examplePath := by
    apply continuous_pi
    intro j
    by_cases h : j.val < 9
    · simp only [examplePath,if_pos h]; exact continuous_id
    · simp only [examplePath,if_neg h]; exact continuous_const
  have good : ∀ᶠ t in 𝓝[>] (0:ℝ), examplePath t ∈ allowedAt s :=
    c.continuousWithinAt.eventually (oa.eventually_mem (example_allowed s))
  have interval : ∀ᶠ t in 𝓝[>] (0:ℝ), 0 < t ∧ t < r := by
    filter_upwards [self_mem_nhdsWithin,
      mem_nhdsWithin_of_mem_nhds (isOpen_Iio.mem_nhds rp)] with t p h
    exact ⟨p,h⟩
  obtain ⟨t,ht,pt,lt⟩ := (good.and interval).exists
  obtain ⟨st,at'⟩ := lt_min_iff.mp lt
  rw [((core_open s).inter oa).interior_eq]
  refine ⟨examplePath t,⟨?_,?_,?_,?_,?_⟩,ht⟩
  · intro i
    fin_cases i <;> exact (abs_of_pos pt).trans_lt st
  · intro i
    fin_cases i <;> exact ⟨pt,at'⟩
  · have pp : t < 2*Real.pi := by linarith [Real.pi_pos]
    intro i
    fin_cases i <;> exact ⟨pt,pp⟩
  · intro i
    fin_cases i <;> change (1:ℝ) < 3/2 ∧ (3:ℝ)/2 < 9/5 <;> norm_num
  · norm_num [examplePath]
    all_goals positivity

theorem table_dimension {s : ℝ} (hs : 0 < s) :
    dimH (trace (clock s 17) '' table s) = 18 := by
  apply le_antisymm
  · exact (dimH_mono (image_mono (table_sub hs))).trans (record_dimension hs).le
  · exact (full_records hs (fun _ h => h.2) (core_inside hs)).ge.trans
      (dimH_mono (image_mono (core_sub s)))

#print axioms core_inside
#print axioms table_dimension
end Wedge.Publication
