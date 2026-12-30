import SeriesSpace
import Mathlib.Analysis.Analytic.ChangeOrigin

/-! Choose a single nonzero scale with a neighborhood in both the base
and the scalar variable. Subtract the vertical restriction exactly. -/
noncomputable section
namespace Wedge.Prepare
open Filter Topology Set
set_option maxHeartbeats 1200000
set_option maxRecDepth 4000
variable {E : Type} [NormedAddCommGroup E] [NormedSpace ℝ E]

theorem select_scale {F : E × ℝ → Alg} {g : E × ℝ → ℝ} {p : E}
    (a : AnalyticAt ℝ F 0)
    (ev : ∀ᶠ z in 𝓝 ((0:E × ℝ),(0:ℝ)), F z.1 (v z.2) =
      g (z.1.1, z.2 * z.1.2) • v z.2)
    (m : ℕ) (vert : ∀ᶠ t : ℝ in 𝓝 0, g (0,t) = t ^ m) :
    ∃ (r : ℝ) (B : E → Alg), r ≠ 0 ∧ AnalyticAt ℝ B p ∧ B p = D ^ m ∧
      ∀ᶠ z in 𝓝 (p, (0:ℝ)), B z.1 (v z.2) = ((r^m)⁻¹ * g (z.1 - p,r * z.2)) • v z.2 := by
  let P := 𝓝 ((0:ℝ),p,(0:ℝ))
  have u : ∀ᶠ a in P, F (a.2.1 - p, a.1) (v a.2.2) =
      g (a.2.1 - p,a.2.2 * a.1) • v a.2.2 := by
    have c : Continuous (fun a : ℝ × E × ℝ => ((a.2.1 - p,a.1),a.2.2)) := by fun_prop
    have h := c.tendsto ((0:ℝ),p,(0:ℝ))
    simp only [sub_self,Prod.mk_zero_zero] at h
    exact h.eventually ev
  have w : ∀ᶠ a in P, F (0,a.1) (v a.2.2) = g (0,a.2.2 * a.1) • v a.2.2 := by
    have c : Continuous (fun a : ℝ × E × ℝ => (((0:E),a.1),a.2.2)) := by fun_prop
    exact (c.tendsto ((0:ℝ),p,(0:ℝ))).eventually ev
  have l : ∀ᶠ a in P, g (0,a.2.2 * a.1) = (a.2.2 * a.1) ^ m := by
    have c : Continuous (fun a : ℝ × E × ℝ => a.2.2 * a.1) := by fun_prop
    have h := c.tendsto ((0:ℝ),p,(0:ℝ))
    simp only [zero_mul] at h
    exact h.eventually vert
  have all := u.and (w.and l)
  unfold P at all
  rw [nhds_prod_eq] at all
  have vary : ∀ᶠ r in 𝓝 (0:ℝ), AnalyticAt ℝ F (0,r) := by
    have c : Continuous (fun r : ℝ => ((0:E),r)) := by fun_prop
    exact (c.tendsto 0).eventually a.eventually_analyticAt
  obtain ⟨r,⟨aa,bb⟩,ne⟩ := ((vary.and all.curry).filter_mono
    (nhdsWithin_le_nhds (s := {(0:ℝ)}ᶜ)) |>.and self_mem_nhdsWithin).exists
  have nr : r ≠ 0 := ne
  let B (x : E) := (r^m)⁻¹ • (F (x-p,r) - F (0,r)) + D ^ m
  refine ⟨r,B,nr,?_,by simp [B],?_⟩
  · have ac : AnalyticAt ℝ (fun x => F (x-p,r)) p := by
      have a' : AnalyticAt ℝ F (p-p,r) := by simpa using aa
      exact a'.comp (f:=fun x => (x-p,r))
        ((analyticAt_id.sub analyticAt_const).prod analyticAt_const)
    have h0 : AnalyticAt ℝ (fun _ : E => F (0,r)) p := analyticAt_const
    have h1 : AnalyticAt ℝ (fun _ : E => (r^m)⁻¹) p := analyticAt_const
    have h2 : AnalyticAt ℝ (fun _ : E => D ^ m) p := analyticAt_const
    exact (h1.smul (ac.sub h0)).add h2
  have small : ∀ᶠ z in 𝓝 (p,(0:ℝ)), ‖z.2‖ < 1 :=
    continuousAt_snd.norm.eventually (gt_mem_nhds (by simp))
  filter_upwards [bb,small] with z hz sz
  rcases hz with ⟨x,y,k⟩
  unfold B
  rw [add_apply,smul_apply,
    sub_apply,x,y,k,v_eigen sz.le,smul_sub,smul_smul,smul_smul,
    mul_comm z.2 r,mul_pow,← mul_assoc,inv_mul_cancel₀ (pow_ne_zero m nr),one_mul,
    sub_add_cancel]

#print axioms select_scale
end Wedge.Prepare
