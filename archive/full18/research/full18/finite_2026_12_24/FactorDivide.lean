import LowerDivision
import Mathlib.Analysis.Analytic.Order

noncomputable section
open Filter Topology Set
namespace Wedge.Factor
set_option maxHeartbeats 1800000
variable {E : Type} [NormedAddCommGroup E] [NormedSpace ℝ E]

variable {x : E} {t : ℝ} {f : E × ℝ → ℝ}

/-- Divide by the last coordinate when the germ vanishes on its zero slice. -/
theorem split_zero (a : AnalyticAt ℝ f (x,0))
    (h : ∀ᶠ y in 𝓝 x, f (y,0) = 0) :
    ∃ g : E × ℝ → ℝ, AnalyticAt ℝ g (x,0) ∧
      ∀ᶠ z in 𝓝 (x,(0:ℝ)), f z = z.2 * g z := by
  let A : E × ℝ →L[ℝ] E × ℝ :=
    (ContinuousLinearMap.fst ℝ E ℝ).prod 0
  have norm : ‖A‖ ≤ 1 := by
    apply ContinuousLinearMap.opNorm_le_bound _ zero_le_one
    intro z
    change ‖(z.1,(0:ℝ))‖ ≤ _
    simp only [Prod.norm_def,norm_zero,one_mul]
    exact max_le_max le_rfl (norm_nonneg _)
  let B := ContinuousLinearMap.snd ℝ E ℝ
  have eq (z : E × ℝ) : z - A z = B z • ((0:E),(1:ℝ)) := by
    change z - (z.1,(0:ℝ)) = z.2 • ((0:E),(1:ℝ))
    ext <;> simp
  obtain ⟨g,ag,fac⟩ := Hadamard.analytic_difference a A norm rfl _ B rfl eq
  have project : Tendsto Prod.fst (𝓝 (x,(0:ℝ))) (𝓝 x) := continuousAt_fst
  refine ⟨g,ag,?_⟩
  filter_upwards [fac,project.eventually h] with z hz hy
  change f z - f (z.1,0) = z.2 * g z at hz
  rwa [hy,sub_zero] at hz

/-- Translate the preceding division to an arbitrary time. -/
theorem split_time (a : AnalyticAt ℝ f (x,t))
    (h : ∀ᶠ y in 𝓝 x, f (y,t) = 0) :
    ∃ g : E × ℝ → ℝ, AnalyticAt ℝ g (x,t) ∧
      ∀ᶠ z in 𝓝 (x,t), f z = (z.2 - t) * g z := by
  let L := fun z : E × ℝ => (z.1,z.2+t)
  let R := fun z : E × ℝ => (z.1,z.2-t)
  have al : AnalyticAt ℝ L (x,0) :=
    analyticAt_fst.prod (analyticAt_snd.add analyticAt_const)
  have ar : AnalyticAt ℝ R (x,t) :=
    analyticAt_fst.prod (analyticAt_snd.sub analyticAt_const)
  have ll : L (x,0) = (x,t) := by simp [L]
  have rr : R (x,t) = (x,0) := by simp [R]
  have k : AnalyticAt ℝ (f ∘ L) (x,0) := (show AnalyticAt ℝ f (L (x,0)) by rwa [ll]).comp al
  obtain ⟨g,ag,fac⟩ := split_zero k (by simpa only [Function.comp_apply,L,zero_add] using h)
  refine ⟨g ∘ R,(show AnalyticAt ℝ g (R (x,t)) by rwa [rr]).comp ar,?_⟩
  have tr : Tendsto R (𝓝 (x,t)) (𝓝 (x,(0:ℝ))) := by
    simpa only [rr] using ar.continuousAt.tendsto
  filter_upwards [tr.eventually fac] with z hz
  simpa only [Function.comp_apply,L,R,sub_add_cancel] using hz

#print axioms split_zero
#print axioms split_time
end Wedge.Factor
