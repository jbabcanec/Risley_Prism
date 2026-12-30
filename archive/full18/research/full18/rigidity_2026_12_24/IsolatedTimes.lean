import UnlimitedDesign
import Mathlib.Analysis.Analytic.IsolatedZeros

/-! The coincidence times of a pair on their common strict domain
are countable provided they contain no interval. This is local at each
transmitting time, even when strict traversal fails between exposures. -/
noncomputable section
namespace Wedge.Tenth
open Set TopologicalSpace Filter Topology
open Wedge.AnalyticOptics Wedge.AnalyticOptics.Record Wedge.Sampling
set_option maxHeartbeats 2200000

theorem analytic_time {x : Parameters} {t : ℝ} (validAt : valid x t) :
    AnalyticAt ℝ (posn x) t := by
  let f (u : ℝ) := startAt (x,u)
  have a : AnalyticAt ℝ f t := by
    apply (analyticAt_pi_iff (f := fun i u => f u i) (e:=t) (𝕜:=ℝ)).mpr
    intro i
    by_cases h : 6 ≤ i.val ∧ i.val < 9
    · simp only [f,startAt,if_pos h]
      exact (analyticAt_const.mul analyticAt_id).add analyticAt_const
    · simp only [f,startAt,if_neg h]
      exact analyticAt_const
  have ht := ((finiteChart zeroTime).2 (f t) ((startDomain x t).mpr validAt))
  have h := (analyticAt_pi_iff (f := fun j y => trace zeroTime y j)
    (e:=f t) (𝕜:=ℝ)).mp ht ()
  have eq : posn x = (fun y => trace zeroTime y ()) ∘ f := by
    funext u
    exact congrArg Scanner.screen (startSnapshot x u).symm
  rw [eq]
  exact h.comp a

theorem isolated {x y : Parameters} (empty : interior (matchAt x y) = ∅)
    {t : ℝ} (ht : t ∈ matchAt x y) :
    ∀ᶠ u in 𝓝 t, u ∈ matchAt x y → u = t := by
  rcases (analytic_time ht.1).eventually_eq_or_eventually_ne (analytic_time ht.2.1) with h|h
  · have op : IsOpen {u | valid x u ∧ valid y u} :=
      (localExposure.1.preimage (continuous_const.prodMk continuous_id)).inter
        (localExposure.1.preimage (continuous_const.prodMk continuous_id))
    have mem : t ∈ interior (matchAt x y) := by
      apply mem_interior_iff_mem_nhds.mpr
      filter_upwards [op.mem_nhds (show t ∈ {u | valid x u ∧ valid y u} from
        ⟨ht.1,ht.2.1⟩),h] with u hu eq
      exact ⟨hu.1,hu.2,eq⟩
    rw [empty] at mem
    exact mem.elim
  · filter_upwards [eventually_nhdsWithin_iff.mp h] with u hu
    intro same
    by_contra ne
    exact hu ne same.2.2

theorem countable_matches {x y : Parameters} (empty : interior (matchAt x y) = ∅) :
    (matchAt x y).Countable := by
  obtain ⟨B,ct,_,base⟩ := exists_countable_basis ℝ
  let A (U : Set ℝ) := {t ∈ U | ∀ u ∈ U, u ∈ matchAt x y ↔ u = t}
  have small (U : Set ℝ) : (A U).Countable := by
    apply Set.Subsingleton.countable
    intro a ha b hb
    exact (hb.2 a ha.1).mp ((ha.2 a ha.1).mpr rfl)
  have allSmall : (⋃ U ∈ B, A U).Countable := ct.biUnion (fun U _ => small U)
  apply allSmall.mono
  intro t ht
  obtain ⟨U,bu,tu,sub⟩ := base.mem_nhds_iff.mp (isolated empty ht)
  refine mem_iUnion₂.mpr ⟨U,bu,tu,fun u hu => ⟨sub hu,?_⟩⟩
  rintro rfl
  exact ht

#print axioms analytic_time
#print axioms isolated
#print axioms countable_matches
end Wedge.Tenth
