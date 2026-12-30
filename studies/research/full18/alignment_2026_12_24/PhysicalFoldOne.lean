import PhysicalFoldRescale
import PhysicalFoldExpansion
import PhysicalFoldZero

/-! A single time-independent expansion at one scaled timestamp
suffices for every schedule of nine distinct real times. -/
noncomputable section
open Filter Topology Set Matrix
namespace Wedge.Fold.Physical
open Wedge.AnalyticOptics
set_option maxHeartbeats 2000000
set_option maxRecDepth 5000

def OneExpansion (t : ℝ) : Prop :=
  ∃ (C : Full → Coord) (R : Full → Plane) (P : Series),
    HasFPowerSeriesAt C P (center t) ∧ AnalyticAt ℝ R (center t) ∧
    (∀ τ w, C (rescale τ w) = C w) ∧
    (∀ᶠ w in 𝓝 (center t), residual unitTime w 0 =
      outputLinear unitTime w.1.1 w.1.2 (C w) 0 + (w.1.2^2 * w.1.1^9) • R w) ∧
    (∀ v : Coord, P 1 (fun _ => liftDir v) = (raw t).mulVec v) ∧
    P 2 (fun _ => liftDir (tangent t)) = (((pivot:ℝ)⁻¹)^2 / 2) • secondVector t

variable {t : ℝ}

theorem expansion_all (one : OneExpansion t) (time : Fin 9 → ℝ) : Expansion time t := by
  obtain ⟨C,R,P,hc,hr,invariant,eq,h₁,h₂⟩ := one
  let rem := fun w : Full => fun i : Fin 9 => (time i)^9 • R (rescale (time i) w)
  refine ⟨C,rem,P,hc,?_,?_,h₁,h₂⟩
  · apply AnalyticAt.pi (f := fun i w => rem w i)
    intro i
    have h : AnalyticAt ℝ R (rescale (time i) (center t)) := by
      rw [rescale_zero]
      exact hr
    exact (const_analytic t ((time i)^9)).smul (h.comp (rescale_analytic t _))
  · have at0 (τ : ℝ) : Tendsto (rescale τ) (𝓝 (center t)) (𝓝 (center t)) := by
      simpa only [rescale_zero] using (rescale_analytic t τ).continuousAt.tendsto
    filter_upwards [Filter.eventually_all.mpr (fun i : Fin 9 => (at0 (time i)).eventually eq)]
      with w hw
    funext i
    rw [Pi.add_apply,Pi.smul_apply,rescale_residual,rescale_output,hw i,invariant]
    simp only [rem,rescale,mul_pow,smul_smul,mul_assoc]

theorem all_nine (ht : t*t = (disc:ℝ)) (one : OneExpansion t)
    {B : ℝ} (hB : 0 < B) (time : Fin 9 → ℝ) (d : Function.Injective time) :
    RegularMultiple time (prior B) :=
  regular_of_expansion d hB ht (expansion_all one time)

#print axioms expansion_all
#print axioms all_nine
end Wedge.Fold.Physical
