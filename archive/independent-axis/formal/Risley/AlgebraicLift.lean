import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Positivity

/-!
# Polynomial identities for the full eighteen-parameter algebraic lift

These lemmas verify local algebraic steps used by the sampled rotor and optical
graph. They do not yet formalize the entire graph, its equivalence to the Python
forward model, sampling conventions, quantifier elimination, or global recovery.
-/

namespace Risley.AlgebraicLift

theorem halfAngleDenominator_pos (h : ℝ) : 0 < 1 + h ^ 2 := by
  positivity

theorem halfAngleRotation_norm (h : ℝ) :
    (1 - h ^ 2) ^ 2 + (2 * h) ^ 2 = (1 + h ^ 2) ^ 2 := by
  ring

theorem initialNormal_norm (a p : ℝ) :
    (a * (1 - p ^ 2)) ^ 2 + (2 * a * p) ^ 2 =
      a ^ 2 * (1 + p ^ 2) ^ 2 := by
  ring

theorem rotorNumerators_norm (h u w : ℝ) :
    ((1 - h ^ 2) * u - 2 * h * w) ^ 2 +
      (2 * h * u + (1 - h ^ 2) * w) ^ 2 =
      (1 + h ^ 2) ^ 2 * (u ^ 2 + w ^ 2) := by
  ring

theorem snell_norm_factorization (c s v chi : ℝ) :
    (-c * v - s * chi) ^ 2 + (-s * v + c * chi) ^ 2 =
      (c ^ 2 + s ^ 2) * (v ^ 2 + chi ^ 2) := by
  ring

theorem snell_unit_direction (c s v chi : ℝ)
    (hface : c ^ 2 + s ^ 2 = 1) (hroot : v ^ 2 + chi ^ 2 = 1) :
    (-c * v - s * chi) ^ 2 + (-s * v + c * chi) ^ 2 = 1 := by
  rw [snell_norm_factorization, hface, hroot]
  simp

theorem intersection_numerator_identity (q z x v p height base : ℝ) :
    q * (height * (q * z - v * x) + (q * (base - height) + v * p) * z -
      base * (q * z - v * x)) -
      v * (p * (q * z - v * x) + (q * (base - height) + v * p) * x) = 0 := by
  ring

theorem guarded_intersection_unique (d numerator l₁ l₂ : ℝ)
    (hd : d ≠ 0) (h₁ : d * l₁ = numerator) (h₂ : d * l₂ = numerator) :
    l₁ = l₂ := by
  have hzero : d * (l₁ - l₂) = 0 := by
    calc
      d * (l₁ - l₂) = d * l₁ - d * l₂ := by ring
      _ = 0 := by rw [h₁, h₂]; ring
  rcases mul_eq_zero.mp hzero with h | h
  · exact (hd h).elim
  · exact sub_eq_zero.mp h

theorem tangentDifference_norm (x y : ℝ) :
    (1 + x * y) ^ 2 + (x - y) ^ 2 = (1 + x ^ 2) * (1 + y ^ 2) := by
  ring

end Risley.AlgebraicLift
