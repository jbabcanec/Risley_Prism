import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith

/-!
# Local forward-direction inequalities for a refracting exit face

The hypotheses below describe normalized incoming/outgoing directions, the
positive refraction branch, and the transmitted glass direction. These lemmas
establish the algebraic margin under those hypotheses. They do not formalize
the complete optical model, its prior-to-hypothesis map, or a recovery method.
-/

namespace Risley.OpticalMargins

/-- The positive-branch inequality implies a useful dot-product lower bound
when the transmitted glass vertical component exceeds the outgoing one. -/
theorem exit_dot_lower (u t x B c s : ℝ)
    (hc : 0 < c) (hBt : t < B)
    (hsnell : c * (u - x) = s * (B - t))
    (hbranch : 0 ≤ c * t - s * u)
    (hunit : u ^ 2 + t ^ 2 = 1) :
    1 ≤ B * t + u * x := by
  have hfactor : c * (B * t + u * x - 1) =
      (B - t) * (c * t - s * u) := by
    calc
      c * (B * t + u * x - 1) =
          c * (B * t + u * x - (u ^ 2 + t ^ 2)) := by rw [hunit]
      _ = c * t * (B - t) - u * (c * (u - x)) := by ring
      _ = c * t * (B - t) - u * (s * (B - t)) := by rw [hsnell]
      _ = (B - t) * (c * t - s * u) := by ring
  have hnonneg : 0 ≤ c * (B * t + u * x - 1) := by
    rw [hfactor]
    exact mul_nonneg (le_of_lt (sub_pos.mpr hBt)) hbranch
  exact sub_nonneg.mp (nonneg_of_mul_nonneg_right hnonneg hc)

/-- A normalized positive-branch exit ray obeys the division-free bound
`z² ≤ 2*n*t`. No sign condition on the face's horizontal component `s` is used. -/
theorem snell_exit_forward_margin (x z u t B n c s : ℝ)
    (hin : x ^ 2 + z ^ 2 = 1) (hout : u ^ 2 + t ^ 2 = 1)
    (hz : 0 < z) (ht : 0 ≤ t) (hn : 1 < n) (hB : 0 ≤ B)
    (hBsq : B ^ 2 = n ^ 2 - x ^ 2) (hc : 0 < c)
    (hsnell : c * (u - x) = s * (B - t))
    (hbranch : 0 ≤ c * t - s * u) :
    z ^ 2 ≤ 2 * n * t := by
  have hn0 : 0 < n := lt_trans zero_lt_one hn
  have hBn : B ≤ n := by
    apply (sq_le_sq₀ hB (le_of_lt hn0)).mp
    nlinarith [sq_nonneg x]
  have hz1 : z ≤ 1 := by
    apply (sq_le_sq₀ (le_of_lt hz) zero_le_one).mp
    nlinarith [sq_nonneg x]
  by_cases hBt : t < B
  · have hdot := exit_dot_lower u t x B c s hc hBt hsnell hbranch hout
    have hprod : B * t ≤ n * t := mul_le_mul_of_nonneg_right hBn ht
    nlinarith [sq_nonneg (u - x), sq_nonneg t]
  · have hnn : (1 : ℝ) < n ^ 2 := by
      simpa using (sq_lt_sq₀ zero_le_one (le_of_lt hn0)).mpr hn
    have hzB : z < B := by
      apply (sq_lt_sq₀ (le_of_lt hz) hB).mp
      nlinarith
    have hzt : z ≤ t := le_trans (le_of_lt hzB) (le_of_not_gt hBt)
    have hzz : z * z ≤ z * 1 := mul_le_mul_of_nonneg_left hz1 (le_of_lt hz)
    have htn : t ≤ n * t := by
      simpa using mul_le_mul_of_nonneg_right (le_of_lt hn) ht
    nlinarith

/-- Any positive glass index at most `181/100` gives the rational lower
bound used for repeated forward-direction estimates on the physical prior. -/
theorem exit_margin_uniform_index (z t n : ℝ)
    (ht : 0 ≤ t) (hn : n ≤ 181 / 100)
    (hmargin : z ^ 2 ≤ 2 * n * t) :
    (50 / 181) * z ^ 2 ≤ t := by
  have hprod : n * t ≤ (181 / 100) * t := mul_le_mul_of_nonneg_right hn ht
  nlinarith

end Risley.OpticalMargins
