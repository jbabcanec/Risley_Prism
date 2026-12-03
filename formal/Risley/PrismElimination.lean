import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Ring

/-!
# Local algebra for eliminating the internal ray of one prism

The first two lemmas are free-polynomial identities. The final lemma transfers
a positive normal-component gap into positive deflection gain. The physical
prior mapping, root-branch equivalence, and transfer-gain upper bound remain
paper arguments; these local lemmas do not prove an inverse algorithm.
-/

namespace Risley.PrismElimination

/-- Ideal-membership identity for the normal-component invariant. When the
glass and air unit equations and tangential Snell equation vanish, this gives
`D²-E²=(Q²+V²)(n²-1)` without introducing an internal glass direction. -/
theorem normal_contrast_identity (x u t B n Q V : ℝ) :
    (Q * B - V * x) ^ 2 - (Q * t - V * u) ^ 2 -
        (Q ^ 2 + V ^ 2) * (n ^ 2 - 1) =
      (Q ^ 2 + V ^ 2) * ((B ^ 2 + x ^ 2 - n ^ 2) - (u ^ 2 + t ^ 2 - 1)) +
        (Q * (u - x) - V * (B - t)) *
          ((Q * x + V * B) + (Q * u + V * t)) := by
  ring

/-- Tangential Snell converts a difference of normal components into the
positive-gain coordinate `C=B-t`. No division by the wedge component is used. -/
theorem gain_difference_identity (x u t B Q V : ℝ) :
    Q * ((Q * B - V * x) - (Q * t - V * u)) -
        (Q ^ 2 + V ^ 2) * (B - t) =
      V * (Q * (u - x) - V * (B - t)) := by
  ring

/-- A positive normal-component gap and the gain identity force positive C.
The prior-dependent proof of `E<D` is a separate hypothesis here. -/
theorem gain_positive (Q R2 D E C : ℝ)
    (hQ : 0 < Q) (hR : 0 < R2) (hgap : E < D)
    (hidentity : Q * (D - E) = R2 * C) :
    0 < C := by
  have hproduct : 0 < R2 * C := by
    rw [← hidentity]
    exact mul_pos hQ (sub_pos.mpr hgap)
  by_contra hC
  have hC0 : C ≤ 0 := le_of_not_gt hC
  have hnonpos : R2 * C ≤ 0 := mul_nonpos_of_nonneg_of_nonpos (le_of_lt hR) hC0
  exact (not_lt_of_ge hnonpos) hproduct

end Risley.PrismElimination
