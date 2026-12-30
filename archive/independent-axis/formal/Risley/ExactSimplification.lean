import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith

/-!
# Algebra underlying the exact optical guard simplification

These local lemmas do not formalize the Python compiler, the original prior
mapping, or full inverse recovery. The selected nonnegative exit root and
strictly positive incoming vertical square imply positive outgoing vertical
direction, so a separate forward guard is redundant under these hypotheses.
-/

namespace Risley.ExactSimplification

theorem forward_output_positive (H X Q B V A E : ℝ)
    (hgap : 0 < H - X ^ 2) (hQ : 0 < Q) (hB : 0 ≤ B)
    (hA : A = Q * X + V * B) (hE : 0 ≤ E)
    (hEsq : E ^ 2 = (Q ^ 2 + V ^ 2) * H - A ^ 2) :
    0 < V * A + Q * E := by
  have hQE : 0 ≤ Q * E := mul_nonneg (le_of_lt hQ) hE
  by_cases hVA : 0 < V * A
  · linarith
  · have hVAle : V * A ≤ 0 := le_of_not_gt hVA
    have haux : Q ^ 2 * X ^ 2 - A ^ 2 =
        (-2 * (V * A)) * B + (V * B) ^ 2 := by
      rw [hA]
      ring
    have hterm : 0 ≤ (-2 * (V * A)) * B := by
      apply mul_nonneg
      · linarith
      · exact hB
    have hauxnn : 0 ≤ Q ^ 2 * X ^ 2 - A ^ 2 := by
      rw [haux]
      exact add_nonneg hterm (sq_nonneg (V * B))
    have hQsq : 0 < Q ^ 2 := by nlinarith
    have hscaled : 0 < Q ^ 2 * (H - X ^ 2) := mul_pos hQsq hgap
    have hinner : 0 < Q ^ 2 * H - A ^ 2 := by nlinarith
    have hfactor : (Q * E) ^ 2 - (V * A) ^ 2 =
        (Q ^ 2 + V ^ 2) * (Q ^ 2 * H - A ^ 2) := by
      calc
        (Q * E) ^ 2 - (V * A) ^ 2 = Q ^ 2 * E ^ 2 - V ^ 2 * A ^ 2 := by ring
        _ = (Q ^ 2 + V ^ 2) * (Q ^ 2 * H - A ^ 2) := by rw [hEsq]; ring
    have hsquares : 0 < (Q * E) ^ 2 - (V * A) ^ 2 := by
      rw [hfactor]
      exact mul_pos (add_pos_of_pos_of_nonneg hQsq (sq_nonneg V)) hinner
    by_contra hnot
    have hsum : Q * E + V * A ≤ 0 := by linarith
    have hdiff : 0 ≤ Q * E - V * A := by linarith
    have hproduct : (Q * E + V * A) * (Q * E - V * A) ≤ 0 :=
      mul_nonpos_of_nonpos_of_nonneg hsum hdiff
    nlinarith

theorem positive_denominator_comparison (T L q : ℝ) (hL : 0 < L) :
    0 ≤ (T - q * L) * L ↔ 0 ≤ T - q * L := by
  constructor
  · intro h
    exact nonneg_of_mul_nonneg_right (by simpa [mul_comm] using h) hL
  · intro h
    exact mul_nonneg h (le_of_lt hL)

theorem positive_rotor_denominator (p h : ℝ) (k : ℕ) :
    0 < (1 + p ^ 2) * (1 + h ^ 2) ^ k := by
  apply mul_pos
  · nlinarith [sq_nonneg p]
  · apply pow_pos
    nlinarith [sq_nonneg h]

end Risley.ExactSimplification
