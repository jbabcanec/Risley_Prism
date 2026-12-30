import LowerDivision
import Mathlib.Analysis.Analytic.Order

noncomputable section
open Filter Topology Set
namespace Wedge.Factor
set_option maxHeartbeats 1800000
variable {E : Type} [NormedAddCommGroup E] [NormedSpace ℝ E]

theorem line_analytic (x v : E) (r : ℝ) :
    AnalyticAt ℝ (fun u : ℝ => x + u • v) r :=
  analyticAt_const.add (analyticAt_id.smul analyticAt_const)

/-- A nonzero analytic germ is nonzero on some line germ. -/
theorem direction [Nontrivial E] {f : E → ℝ} {x : E} (a : AnalyticAt ℝ f x)
    (h : ¬ ∀ᶠ y in 𝓝 x, f y = 0) :
    ∃ v : E, v ≠ 0 ∧ ¬ ∀ᶠ r : ℝ in 𝓝 0, f (x + r • v) = 0 := by
  by_cases e : f x = 0
  · obtain ⟨ε,ep,b⟩ := Metric.eventually_nhds_iff.mp a.eventually_analyticAt
    obtain ⟨y,k,d⟩ := ((not_eventually.mp h).and_eventually
      (show ∀ᶠ y in 𝓝 x, dist y x < ε from Metric.ball_mem_nhds _ ep)).exists
    have ne : y - x ≠ 0 := sub_ne_zero.mpr (fun eq => k (eq ▸ e))
    refine ⟨y-x,ne,?_⟩
    intro zero
    have ac : AnalyticOnNhd ℝ (fun r : ℝ => f (x + r • (y-x))) (Icc 0 1) := by
      intro r hr
      have mem : dist (x + r • (y-x)) x < ε := by
        rw [dist_eq_norm_sub,add_sub_cancel_left,norm_smul,Real.norm_eq_abs,abs_of_nonneg hr.1]
        rw [dist_eq_norm_sub] at d
        exact (mul_le_of_le_one_left (norm_nonneg _) hr.2).trans_lt d
      exact (b mem).comp (f := fun u : ℝ => x + u • (y-x)) (line_analytic x (y-x) r)
    have all := ac.eqOn_of_preconnected_of_eventuallyEq analyticOnNhd_const isPreconnected_Icc
      (left_mem_Icc.mpr (by norm_num : (0:ℝ) ≤ 1)) zero
    have val := all (right_mem_Icc.mpr (by norm_num : (0:ℝ) ≤ 1))
    apply k
    simpa only [one_smul,add_sub_cancel] using val
  · obtain ⟨v,hv⟩ := exists_ne (0:E)
    refine ⟨v,hv,?_⟩
    intro zero
    exact e (by simpa only [zero_smul,add_zero] using zero.self_of_nhds)

/-- A germ divisible by all powers of the time displacement vanishes.
Testing a single line suffices once a nonzero germ has been chosen. -/
theorem no_infinite_divisibility {f : E × ℝ → ℝ} {x : E} {t : ℝ}
    (a : AnalyticAt ℝ f (x,t)) (h : ¬ ∀ᶠ z in 𝓝 (x,t), f z = 0)
    (all : ∀ n : ℕ, ∃ g : E × ℝ → ℝ, AnalyticAt ℝ g (x,t) ∧
      ∀ᶠ z in 𝓝 (x,t), f z = (z.2 - t)^n * g z) : False := by
  obtain ⟨v,_,nonzero⟩ := direction a h
  let L := fun u : ℝ => (x,t) + u • v
  have zero : L 0 = (x,t) := by simp [L]
  have al : AnalyticAt ℝ L 0 := line_analytic (x,t) v 0
  have comp {g : E × ℝ → ℝ} (ag : AnalyticAt ℝ g (x,t)) :
      AnalyticAt ℝ (g ∘ L) 0 := (show AnalyticAt ℝ g (L 0) by rwa [zero]).comp al
  have finite : analyticOrderAt (f ∘ L) 0 ≠ ⊤ := mt analyticOrderAt_eq_top.mp nonzero
  obtain ⟨n,hn⟩ := ENat.ne_top_iff_exists.mp finite
  obtain ⟨g,ag,eq⟩ := all (n+1)
  have lower : ↑(n+1 : ℕ) ≤ analyticOrderAt (f ∘ L) 0 := by
    apply (natCast_le_analyticOrderAt (comp a)).mpr
    refine ⟨fun u => v.2^(n+1) * (g ∘ L) u,analyticAt_const.mul (comp ag),?_⟩
    have l : Tendsto L (𝓝 0) (𝓝 (x,t)) := by simpa only [zero] using al.continuousAt.tendsto
    filter_upwards [l.eventually eq] with u hu
    have time : (L u).2 - t = u * v.2 := by simp [L]
    rw [Function.comp_apply,hu,time,sub_zero,smul_eq_mul,mul_pow,mul_assoc]
    rfl
  rw [← hn] at lower
  exact (not_le_of_gt (show n < n+1 from Nat.lt_succ_self _)) (by exact_mod_cast lower)

#print axioms direction
#print axioms no_infinite_divisibility
end Wedge.Factor
