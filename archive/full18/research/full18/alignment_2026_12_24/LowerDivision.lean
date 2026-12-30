import LowerHadamard
import Mathlib.Tactic.FieldSimp
noncomputable section
open Filter Topology
open scoped NNReal ENNReal
namespace Wedge.Hadamard
set_option maxHeartbeats 1500000
variable {E F : Type} [NormedAddCommGroup E] [NormedSpace ℝ E]
  [NormedAddCommGroup F] [NormedSpace ℝ F]

theorem divided_radius (A : E →L[ℝ] E) (a : ‖A‖ ≤ 1) (v : E)
    (P : FormalMultilinearSeries ℝ E F) (h : 0 < P.radius) : 0 < (divided A v P).radius := by
  obtain ⟨C,r,hC,hr,b⟩ := P.le_mul_pow_of_radius_pos h
  let ρ : ℝ≥0 := ⟨(2*r)⁻¹,by positivity⟩
  have p : 0 < ρ := by change (0:ℝ) < (2*r)⁻¹; positivity
  apply lt_of_lt_of_le (show (0:ℝ≥0∞) < ρ by exact_mod_cast p)
  apply (divided A v P).le_radius_of_bound (C*r*‖v‖)
  intro n
  have k : (n:ℝ)+1 ≤ 2^n := by exact_mod_cast (Nat.lt_two_pow_self (n := n))
  calc
    _ ≤ ((n:ℝ)+1) * (‖P (n+1)‖ * ‖v‖) * ρ.val^n :=
      mul_le_mul_of_nonneg_right (divided_norm A a v P n) (by positivity)
    _ ≤ 2^n * ((C*r^(n+1))*‖v‖) * ρ.val^n := by
      exact mul_le_mul_of_nonneg_right
        (mul_le_mul k (mul_le_mul_of_nonneg_right (b (n+1)) (norm_nonneg _))
          (by positivity) (by positivity)) (by positivity)
    _ = C*r*‖v‖ := by
      change 2^n * ((C*r^(n+1))*‖v‖) * ((2*r)⁻¹)^n = _
      rw [inv_pow,mul_pow,pow_succ]
      field_simp

variable [CompleteSpace F]

theorem analytic_difference {f : E → F} {x : E} (h : AnalyticAt ℝ f x)
    (A : E →L[ℝ] E) (a : ‖A‖ ≤ 1) (fix : A x = x) (v : E) (r : E →L[ℝ] ℝ)
    (zero : r x = 0) (eq : ∀ y : E, y - A y = r y • v) :
    ∃ g : E → F, AnalyticAt ℝ g x ∧ ∀ᶠ y in 𝓝 x, f y - f (A y) = r y • g y := by
  obtain ⟨P,hp⟩ := h
  let Q := divided A v P
  have hQ := (Q.hasFPowerSeriesOnBall (divided_radius A a v P hp.radius_pos)).hasFPowerSeriesAt
  have ana : AnalyticAt ℝ (fun y => Q.sum (y-x)) x := by
    simpa only [zero_add] using hQ.analyticAt.comp_sub x
  refine ⟨_,ana,?_⟩
  have ca : Tendsto A (𝓝 x) (𝓝 x) := by simpa only [fix] using A.continuous.tendsto x
  have cs : Tendsto (fun y => y-x) (𝓝 x) (𝓝 0) := by
    have hc : Continuous (fun y : E => y-x) := continuous_id.sub continuous_const
    simpa only [sub_self] using hc.tendsto x
  filter_upwards [hp.eventually_hasSum_sub,ca.eventually hp.eventually_hasSum_sub,
    cs.eventually hQ.eventually_hasSum] with y hy ha hq
  rw [← fix,← map_sub] at ha
  rw [zero_add] at hq
  have tail := (hasSum_nat_add_iff' 1).mpr (hy.sub ha)
  have delta : y-x - A (y-x) = r y • v := by
    simpa only [map_sub,zero,sub_zero] using eq (y-x)
  have first : P 0 (fun _ => y-x) - P 0 (fun _ => A (y-x)) = 0 := by
    rw [hp.coeff_zero,hp.coeff_zero,sub_self]
  have hs := hq.const_smul (r y)
  simp only [Finset.sum_range_one,first,sub_zero] at tail
  apply tail.unique
  simpa only [Q,telescope A v P (y-x) (r y) delta] using hs

#print axioms divided_radius
#print axioms analytic_difference
end Wedge.Hadamard
