import TimesTameTable
import ArbitraryRivalDimension
import Mathlib.Analysis.Normed.Module.HahnBanach

/-! A regular competing scanner is locally an analytic function of
the true scanner. On an identifying schedule the joint equality of all
ten positions is a nontrivial analytic condition on this graph. -/
noncomputable section
namespace Wedge.Tame
open Set Filter Topology TopologicalSpace Wedge.AnalyticOptics Wedge.AnalyticOptics.Record
open Wedge.Tenth Wedge.Arbitrary Wedge.Fold Wedge.GlobalReduction
set_option maxHeartbeats 2200000
set_option maxRecDepth 5000
variable {τ : Times} {P : Set Parameters}

open Wedge.Publication Wedge.Dimension Wedge.Specialization
variable {B : ℝ} {I : Set ℝ} {t : ℝ}

theorem vector_zero {E : Type} [NormedAddCommGroup E] [NormedSpace ℝ E]
    {f : Parameters → E} {U : Set Parameters}
    (a : AnalyticOnNhd ℝ f U) (conn : IsPreconnected U) (nz : ∃ z ∈ U, f z ≠ 0) :
    dimH {x ∈ U | f x = 0} ≤ 17 := by
  obtain ⟨z,hz,ne⟩ := nz
  obtain ⟨L,_,e⟩ := exists_dual_vector ℝ (f z) (norm_ne_zero_iff.mpr ne)
  have k : L (f z) ≠ 0 := by
    rw [e]
    exact RCLike.ofReal_ne_zero.mpr (norm_ne_zero_iff.mpr ne)
  have b : AnalyticOnNhd ℝ (L ∘ f) U := fun x hx => (L.analyticAt _).comp (a x hx)
  apply le_trans (dimH_mono ?_) (analytic_zeros b conn ⟨z,hz,k⟩)
  rintro x ⟨hx,zero⟩
  exact ⟨hx,by simp only [Function.comp_apply,zero,map_zero]⟩

def regularPairs (B : ℝ) (τ : Times) (t : ℝ) : Set Pair :=
  let S := interior (box B) ∩ domain (tenth τ t)
  {p ∈ S ×ˢ S | p.1 ≠ p.2 ∧ trace (tenth τ t) p.1 = trace (tenth τ t) p.2 ∧
    Function.Injective (fderiv ℝ (flattened τ) p.2)}

theorem regular_dimension (good : t ∉ failures (box B) τ) :
    dimH (regularPairs B τ t) ≤ 17 := by
  by_contra! gt
  obtain ⟨⟨x,y⟩,⟨⟨hx,hy⟩,ne,eq,reg⟩,large⟩ := exists_mem_nhdsWithin_lt_dimH_of_lt_dimH gt
  let S := interior (box B) ∩ domain (tenth τ t)
  have op : IsOpen S := isOpen_interior.inter (finiteChart _).1
  obtain ⟨g,a,e,inv⟩ := analytic_branch (first_part hx.2).1 (first_part hy.2).1
    (first_trace eq).1 reg
  have away : ∀ᶠ u in 𝓝 x, u ≠ g u := by
    have h : x - g x ≠ 0 := sub_ne_zero.mpr (by rw [e]; exact ne)
    filter_upwards [(continuousAt_id.sub a.continuousAt).eventually_ne h] with u hu
    exact sub_ne_zero.mp hu
  have near : ∀ᶠ u in 𝓝 x, u ∈ S ∧ g u ∈ S ∧ u ≠ g u ∧ AnalyticAt ℝ g u :=
    (op.eventually_mem hx).and ((a.continuousAt.eventually (op.eventually_mem
      (show g x ∈ S by rw [e]; exact hy))).and (away.and a.eventually_analyticAt))
  obtain ⟨r,pos,k⟩ := Metric.mem_nhds_iff.mp near
  let U := Metric.ball x r
  let F := trace (tenth τ t)
  let H := fun u => F u - F (g u)
  have aa : AnalyticOnNhd ℝ H U := fun u m =>
    ((finiteChart (tenth τ t)).2 _ (k m).1.2).sub
      (((finiteChart _).2 _ (k m).2.1.2).comp (k m).2.2.2)
  have nz : ∃ z ∈ U, H z ≠ 0 := by
    by_contra! h
    apply good
    refine ⟨x,interior_maximal (show U ⊆ exceptions (box B) τ t from ?_) Metric.isOpen_ball (Metric.mem_ball_self pos)⟩
    intro z hz
    obtain ⟨⟨b,d⟩,⟨c,j⟩,n,_⟩ := k hz
    obtain ⟨dx,vx⟩ := first_part d
    obtain ⟨dy,vy⟩ := first_part j
    have tie : F z = F (g z) := sub_eq_zero.mp (h z hz)
    obtain ⟨same,q⟩ := first_trace tie
    exact ⟨g z,⟨interior_subset b,interior_subset c,n,dx,dy,same⟩,vx,vy,q⟩
  let A := {u ∈ U | H u = 0}
  let G := fun u => (u,g u)
  have ag : AnalyticOnNhd ℝ G A := fun u m => analyticAt_id.prod (k m.1).2.2.2
  have small : dimH (G '' A) ≤ 17 :=
    (analytic_image ag).trans (vector_zero aa (convex_ball _ _).isPreconnected nz)
  apply (large _ ?_).not_ge small
  have radius : ∀ᶠ p : Pair in 𝓝 (x,y), p.1 ∈ U :=
    continuousAt_fst.eventually (Metric.ball_mem_nhds x pos)
  have branch : ∀ᶠ p : Pair in 𝓝 (x,y), ∀ z, trace τ z = trace τ p.2 → g z = p.2 :=
    continuousAt_snd.eventually inv
  filter_upwards [self_mem_nhdsWithin,radius.filter_mono nhdsWithin_le_nhds,
    branch.filter_mono nhdsWithin_le_nhds] with p hp m b
  have idy := b _ (first_trace hp.2.2.1).1
  refine ⟨p.1,⟨m,?_⟩,Prod.ext rfl idy⟩
  change F p.1 - F (g p.1) = 0
  rw [idy]
  exact sub_eq_zero.mpr hp.2.2.1

#print axioms vector_zero
#print axioms regular_dimension
end Wedge.Tame
