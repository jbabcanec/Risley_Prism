/-
Copyright (c) 2026 Joseph Babcanec. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Joseph Babcanec
-/
import Mathlib

/-!
# Model algebra: phase compensation and the refraction readout

The two model identities that carry the hardware floors and the
certified forward model (`risley_lattice/fmodel.py`), previously
"validated by parity testing", now proved:

* `phase_compensation` : the model depends on `(N, α_y)` only through
  the rotation angle `2πNt + α_y·π/180`; the compensated direction
  (`δ` in speed, `−360·δ·t_c` degrees in orientation) shifts that
  angle by exactly `2πδ(t − t_c)` — the identity that cancels the
  `T`-amplification and gives the closed-form speed floors
  `err ≥ ε/(πTW)`.
* `cos_compensated_dev` / `sin_compensated_dev` : the resulting
  pointwise deviation bound `≤ 2π|δ||t − t_c|`.
* `refraction_tangent` : `tan(sign(a)·arccos(b/√(a²+b²))) = a/b` for
  `b > 0` — the exact collapse of core's arccos/degrees round trip
  used by the certified model.
-/

open Real

/-- The compensated direction shifts the prism rotation angle by
exactly `2πδ(t − t_c)`. -/
theorem phase_compensation (N ay δ tc t : ℝ) :
    2 * π * (N + δ) * t + (ay - 360 * δ * tc) * (π / 180)
      = (2 * π * N * t + ay * (π / 180)) + 2 * π * δ * (t - tc) := by
  ring

/-- Pointwise deviation of the cosine factor along the compensated
direction. -/
theorem cos_compensated_dev (N ay δ tc t : ℝ) :
    |cos (2 * π * (N + δ) * t + (ay - 360 * δ * tc) * (π / 180))
      - cos (2 * π * N * t + ay * (π / 180))|
      ≤ 2 * π * |δ| * |t - tc| := by
  rw [phase_compensation]
  have hlip : |cos ((2 * π * N * t + ay * (π / 180)) + 2 * π * δ * (t - tc))
      - cos (2 * π * N * t + ay * (π / 180))|
      ≤ |((2 * π * N * t + ay * (π / 180)) + 2 * π * δ * (t - tc))
        - (2 * π * N * t + ay * (π / 180))| := by
    have := Real.lipschitzWith_cos.dist_le_mul
      ((2 * π * N * t + ay * (π / 180)) + 2 * π * δ * (t - tc))
      (2 * π * N * t + ay * (π / 180))
    simpa [Real.dist_eq] using this
  refine hlip.trans (le_of_eq ?_)
  have h1 : ((2 * π * N * t + ay * (π / 180)) + 2 * π * δ * (t - tc))
      - (2 * π * N * t + ay * (π / 180)) = 2 * π * δ * (t - tc) := by
    ring
  rw [h1, abs_mul, abs_mul]
  have : |2 * π| = 2 * π := abs_of_nonneg (by positivity)
  rw [this]

/-- Same bound for the sine factor. -/
theorem sin_compensated_dev (N ay δ tc t : ℝ) :
    |sin (2 * π * (N + δ) * t + (ay - 360 * δ * tc) * (π / 180))
      - sin (2 * π * N * t + ay * (π / 180))|
      ≤ 2 * π * |δ| * |t - tc| := by
  rw [phase_compensation]
  have hlip : |sin ((2 * π * N * t + ay * (π / 180)) + 2 * π * δ * (t - tc))
      - sin (2 * π * N * t + ay * (π / 180))|
      ≤ |((2 * π * N * t + ay * (π / 180)) + 2 * π * δ * (t - tc))
        - (2 * π * N * t + ay * (π / 180))| := by
    have := Real.lipschitzWith_sin.dist_le_mul
      ((2 * π * N * t + ay * (π / 180)) + 2 * π * δ * (t - tc))
      (2 * π * N * t + ay * (π / 180))
    simpa [Real.dist_eq] using this
  refine hlip.trans (le_of_eq ?_)
  have h1 : ((2 * π * N * t + ay * (π / 180)) + 2 * π * δ * (t - tc))
      - (2 * π * N * t + ay * (π / 180)) = 2 * π * δ * (t - tc) := by
    ring
  rw [h1, abs_mul, abs_mul]
  have : |2 * π| = 2 * π := abs_of_nonneg (by positivity)
  rw [this]

/-- The refraction readout collapse: `core`'s
`sign(a)·arccos(b/√(a²+b²))` post-composed with `tan` equals `a/b`
exactly, whenever the forward component `b` is positive. -/
theorem refraction_tangent (a b : ℝ) (hb : 0 < b) :
    tan (Real.sign a * arccos (b / sqrt (a ^ 2 + b ^ 2))) = a / b := by
  have hab : (0 : ℝ) < a ^ 2 + b ^ 2 := by positivity
  have hs : (0 : ℝ) < sqrt (a ^ 2 + b ^ 2) := Real.sqrt_pos.mpr hab
  have hx : (1 : ℝ) - (b / sqrt (a ^ 2 + b ^ 2)) ^ 2
      = a ^ 2 / (a ^ 2 + b ^ 2) := by
    rw [div_pow, Real.sq_sqrt hab.le]
    field_simp
    ring
  have hsq : sqrt ((1 : ℝ) - (b / sqrt (a ^ 2 + b ^ 2)) ^ 2)
      = |a| / sqrt (a ^ 2 + b ^ 2) := by
    rw [hx, Real.sqrt_div (by positivity) _, Real.sqrt_sq_eq_abs]
  have htan : tan (arccos (b / sqrt (a ^ 2 + b ^ 2))) = |a| / b := by
    rw [Real.tan_arccos, hsq]
    rw [div_div_div_cancel_right₀]
    exact hs.ne'
  rcases lt_trichotomy a 0 with hneg | hzero | hpos
  · rw [Real.sign_of_neg hneg, neg_one_mul, Real.tan_neg, htan,
      abs_of_neg hneg]
    field_simp
  · rw [hzero, Real.sign_zero, zero_mul, Real.tan_zero]
    simp
  · rw [Real.sign_of_pos hpos, one_mul, htan, abs_of_pos hpos]
