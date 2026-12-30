import Launch
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Bounds
import Mathlib.Analysis.Real.Pi.Bounds

namespace PhaseScan
open Real

/-- Each launch angle is at most two degrees in magnitude. -/
theorem snell_tan_bound {x : ℝ} (hx : |x| ≤ π/90) : |tan x| ≤ 0.0352 := by
  have ht : |x| ≤ 0.035 := by linarith only [hx,pi_lt_d2]
  have hc : 0.999 ≤ cos x := by
    nlinarith only [one_sub_sq_div_two_le_cos (x := x),abs_le.mp ht]
  have hp : 0 < cos x := by linarith only [hc]
  rw [tan_eq_sin_div_cos,abs_div,abs_of_pos hp,div_le_iff₀ hp]
  linarith only [hc,abs_sin_le_abs (x := x),ht]

theorem snell_q_angles {x y z : ℝ} (hx : |x| ≤ π/90) (hy : |y| ≤ π/90)
    (hz : z^2 * (1 + (tan x^2 + tan y^2)) = 1) :
    (tan x*z)^2 + (tan y*z)^2 ≤ (0.05:ℝ)^2 :=
  snell_q_bound (snell_tan_bound hx) (snell_tan_bound hy) hz

/-- The full apex range ends at eighteen degrees. -/
theorem snell_r_tan_bound {x : ℝ} (hx : 0 ≤ x) (hu : x ≤ π/10) : tan x ≤ 0.325 := by
  have h5 : (2.236:ℝ) ≤ √5 := by
    nlinarith only [sq_sqrt (by norm_num : (0:ℝ) ≤ 5),sqrt_nonneg (5:ℝ)]
  have hc : 0.809 ≤ cos (2*x) := by
    have h := cos_le_cos_of_nonneg_of_le_pi (x := 2*x) (y := π/5)
      (by linarith only [hx]) (by linarith only [pi_pos]) (by linarith only [hu])
    rw [cos_pi_div_five] at h
    linarith only [h,h5]
  rw [cos_two_mul'] at hc
  have hp := cos_pos_of_mem_Ioo (x := x)
    ⟨by linarith only [pi_pos,hx],by linarith only [pi_pos,hu]⟩
  have hs : sin x ^ 2 ≤ (0.325 * cos x)^2 := by
    linarith only [hc,cos_sq_add_sin_sq x]
  rw [tan_eq_sin_div_cos, div_le_iff₀ hp]
  nlinarith only [hs,hp]

end PhaseScan

#print axioms PhaseScan.snell_tan_bound
#print axioms PhaseScan.snell_q_angles
#print axioms PhaseScan.snell_r_tan_bound
