import Seventeen

/-! A nonempty open set of admissible scanners for each positive
sampling frequency. Start from flat plates and perturb the rates,
wedges and phases into their open ranges. -/
noncomputable section
namespace Wedge.Dimension
open Set Filter Topology Wedge.AnalyticOptics.Record Wedge.Witness Wedge.Sampling
set_option maxHeartbeats 2200000
set_option maxRecDepth 4000

def seed (t : ℝ) : Parameters :=
  fun j => if j.val < 9 then t else if j.val < 14 then 2 else 0

theorem seed_allowed (s : ℝ) : seed 0 ∈ allowedAt s := by
  rw [allowed_iff]
  have eq : Sampling.scale (20 / s) (seed 0) = seed 0 := by
    funext j
    by_cases h : j.val < 3
    · simp only [Sampling.scale,if_pos h,seed,if_pos (show j.val < 9 by omega),mul_zero]
    · simp only [Sampling.scale,if_neg h]
  rw [eq]
  apply flat_subset (fun {_} => flat_allowed)
  have zero : Principal 0 := by
    exact ⟨by linarith [Real.pi_pos],by linarith [Real.pi_pos]⟩
  refine ⟨?_,?_,by norm_num [seed],by norm_num [seed],?_,?_⟩
  · intro i
    fin_cases i <;> rfl
  · intro i
    fin_cases i <;> change (1:ℝ) < 2 <;> norm_num
  · exact zero
  · exact zero

theorem core_nonempty {s : ℝ} (hs : 0 < s) :
    (interior {x ∈ allowedAt s | Flow.Range s x}).Nonempty := by
  let r := min (s/2) (Real.pi/10)
  have rp : 0 < r := lt_min (by positivity) (by positivity)
  have oa : IsOpen (allowedAt s) := by
    have e : allowedAt s = Sampling.scale (20/s) ⁻¹' allowed := by
      ext x
      exact allowed_iff s x
    rw [e]
    exact allowed_open.preimage (scale_continuous _)
  have c : Continuous seed := by
    apply continuous_pi
    intro j
    by_cases h : j.val < 9
    · simp only [seed,if_pos h]
      exact continuous_id
    · simp only [seed,if_neg h]
      exact continuous_const
  have good : ∀ᶠ t in 𝓝[>] (0:ℝ), seed t ∈ allowedAt s :=
    c.continuousWithinAt.eventually (oa.eventually_mem (seed_allowed s))
  have interval : ∀ᶠ t in 𝓝[>] (0:ℝ), 0 < t ∧ t < r := by
    filter_upwards [self_mem_nhdsWithin,
      mem_nhdsWithin_of_mem_nhds (isOpen_Iio.mem_nhds rp)] with t p h
    exact ⟨p,h⟩
  obtain ⟨t,ht,pt,lt⟩ := (good.and interval).exists
  refine ⟨seed t,mem_interior_iff_mem_nhds.mpr ?_⟩
  have near : ∀ᶠ x in 𝓝 (seed t), ∀ j : Fin 18, j.val < 9 → x j ∈ Ioo 0 r := by
    apply Filter.eventually_all.mpr
    intro j
    by_cases h : j.val < 9
    · have e : seed t j ∈ Ioo 0 r := by simpa only [seed,if_pos h] using
        (show t ∈ Ioo 0 r from ⟨pt,lt⟩)
      exact ((continuous_apply j).continuousAt.eventually (isOpen_Ioo.eventually_mem e)).mono
        (fun _ a _ => a)
    exact Filter.Eventually.of_forall fun _ a => (h a).elim
  filter_upwards [oa.eventually_mem ht,near] with x hx z
  have b (j : Fin 18) (hj : j.val < 9) :
      0 < x j ∧ x j < s/2 ∧ x j < Real.pi/10 :=
    ⟨(z j hj).1,lt_min_iff.mp (z j hj).2⟩
  refine ⟨hx,?_,?_,?_,fun i => (hx.2 i).le⟩
  · intro i
    obtain ⟨p,a,_⟩ := b (Fin.castLE (by decide : 3 ≤ 18) i) (by revert i; decide)
    exact (abs_of_pos p).trans_lt a
  · intro i
    obtain ⟨p,_,a⟩ := b (Fin.castLE (by decide : 3 ≤ 18) i + 3) (by revert i; decide)
    exact ⟨p.le,a.le⟩
  · intro i
    obtain ⟨p,_,a⟩ := b (Fin.castLE (by decide : 3 ≤ 18) i + 6) (by revert i; decide)
    exact ⟨p.le,a.trans (by linarith [Real.pi_pos])⟩

#print axioms seed_allowed
#print axioms core_nonempty
end Wedge.Dimension
