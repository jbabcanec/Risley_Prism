import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Ring

/-!
# Local lemmas for the bounded projective outer lift

These results establish endpoint finiteness, a root-free reciprocal scale bound,
and finite-point line incidence. They do not formalize the complete optical
graph, its rational bounds, Python implementation, or global inverse algorithm.
-/

namespace Risley.ProjectiveLift

/-- A normalized point on a finite workpiece plane satisfying finite observation
bands cannot have zero projective scale. No uniform nongrazing margin is used. -/
theorem observed_endpoint_scale_pos (p h s B lo hi : ℝ)
    (hnorm : p ^ 2 + h ^ 2 + s ^ 2 = 1)
    (hs : 0 ≤ s) (hplane : h = B * s)
    (hlower : lo * s ≤ p) (hupper : p ≤ hi * s) :
    0 < s := by
  have hsne : s ≠ 0 := by
    intro hs0
    have hp_le : p ≤ 0 := by simpa [hs0] using hupper
    have hp_ge : 0 ≤ p := by simpa [hs0] using hlower
    have hp0 : p = 0 := le_antisymm hp_le hp_ge
    have hh0 : h = 0 := by simpa [hs0] using hplane
    simp [hs0, hp0, hh0] at hnorm
  exact lt_of_le_of_ne hs (Ne.symm hsne)

/-- For a normalized nonnegative scale, a quadratic lower bound implies the
root-free inequality used to insert the rational bound `s ≥ 1/K`. -/
theorem endpoint_scale_linear_lower (s K : ℝ)
    (hs0 : 0 ≤ s) (hs1 : s ≤ 1) (hK : 0 ≤ K)
    (hquadratic : 1 ≤ K * s ^ 2) :
    1 ≤ K * s := by
  have hmul : s * s ≤ s * 1 := mul_le_mul_of_nonneg_left hs1 hs0
  have hsquare : s ^ 2 ≤ s := by simpa [pow_two] using hmul
  exact le_trans hquadratic (mul_le_mul_of_nonneg_left hsquare hK)

/-- Writing homogeneous points as `(P*s,H*s,s)` and `(P'*s',H'*s',s')`,
the projective ray-line equation is exactly finite affine collinearity when
both scales are nonzero. The coordinates P,H are dimensionless (physical
positions divided by the fixed length scale). -/
theorem finite_point_line_incidence (P H P' H' s s' X Z : ℝ)
    (hs : s ≠ 0) (hs' : s' ≠ 0) :
    ((s * Z) * (P' * s') + (-s * X) * (H' * s') +
      (X * (H * s) - Z * (P * s)) * s' = 0) ↔
      Z * (P' - P) - X * (H' - H) = 0 := by
  have hfactor :
      (s * Z) * (P' * s') + (-s * X) * (H' * s') +
        (X * (H * s) - Z * (P * s)) * s' =
        (s * s') * (Z * (P' - P) - X * (H' - H)) := by
    ring
  rw [hfactor]
  constructor
  · intro hzero
    rcases mul_eq_zero.mp hzero with hscale | hline
    · exact ((mul_ne_zero hs hs') hscale).elim
    · exact hline
  · intro hline
    simp [hline]

end Risley.ProjectiveLift
