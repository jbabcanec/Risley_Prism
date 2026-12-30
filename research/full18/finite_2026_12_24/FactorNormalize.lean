import Mathlib.Analysis.Analytic.Order
import Mathlib.Analysis.Analytic.Constructions

open Set Topology Filter
noncomputable section
namespace Wedge.Prepare
set_option maxHeartbeats 1500000

/-- Translate to the origin and divide by the analytic unit in the
vertical restriction. The central restriction is then a pure power. -/
theorem normalize {E : Type} [NormedAddCommGroup E] [NormedSpace ℝ E]
    {p : E} {f : E × ℝ → ℝ} (hf : AnalyticAt ℝ f (p,0))
    (hn : ¬ ∀ᶠ r : ℝ in 𝓝 0, f (p,r) = 0) :
    ∃ (m : ℕ) (g : E × ℝ → ℝ), AnalyticAt ℝ g 0 ∧
      (∀ᶠ t : ℝ in 𝓝 0, g (0,t) = t ^ m) ∧
      ∀ᶠ z in 𝓝 (p,(0:ℝ)), f z = 0 ↔ g (z.1 - p,z.2) = 0 := by
  have a : AnalyticAt ℝ (fun u : ℝ => f (p,u)) 0 :=
    hf.comp (f := fun u : ℝ => (p,u)) (analyticAt_const.prod analyticAt_id)
  obtain ⟨m,h,ah,nz,e⟩ := a.exists_eventuallyEq_pow_smul_nonzero_iff.mpr hn
  let L := fun z : E × ℝ => (z.1+p,z.2)
  have al : AnalyticAt ℝ L 0 :=
    (analyticAt_fst.add analyticAt_const).prod analyticAt_snd
  have lp : L 0 = (p,0) := by simp [L]
  have af : AnalyticAt ℝ (f ∘ L) 0 :=
    (show AnalyticAt ℝ f (L 0) by rwa [lp]).comp al
  have ag : AnalyticAt ℝ (h ∘ Prod.snd) (0 : E × ℝ) :=
    ah.comp (f := fun z : E × ℝ => z.2) analyticAt_snd
  let g := fun z : E × ℝ => f (L z) / h z.2
  refine ⟨m,g,af.fun_div ag nz,?_,?_⟩
  · filter_upwards [e,ah.continuousAt.eventually_ne nz] with r eq hr
    change f ((0:E)+p,r) / h r = _
    rw [zero_add,eq,sub_zero,smul_eq_mul,mul_div_cancel_right₀ _ hr]
  · have t : Tendsto Prod.snd (𝓝 (p,(0:ℝ))) (𝓝 0) := continuousAt_snd
    filter_upwards [t.eventually (ah.continuousAt.eventually_ne nz)] with z hz
    change f z = 0 ↔ f (z.1 - p + p,z.2) / h z.2 = 0
    rw [sub_add_cancel,div_eq_zero_iff,or_iff_left hz]

#print axioms normalize
end Wedge.Prepare
