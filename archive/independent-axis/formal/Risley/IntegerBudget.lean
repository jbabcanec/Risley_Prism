import Risley.RationalBudget
import Mathlib.Tactic.FieldSimp

namespace Risley.UniformRecovery
open scoped BigOperators

/-- Fixed-denominator certificate. The checker uses only natural-number
addition, multiplication and comparisons, avoiding large rational reductions. -/
structure IntegerBudget (n N : ℕ) where
  matrixScale : ℕ
  errorScale : ℕ
  matrix : Fin n → Fin n → ℕ
  forcing : Fin n → ℕ
  errors : Fin (N + 1) → Fin n → ℕ
  targetNumerator : ℕ
  targetDenominator : ℕ

def IntegerBudget.Valid {n N : ℕ} (b : IntegerBudget n N) : Prop :=
  0 < b.matrixScale ∧ 0 < b.errorScale ∧ 0 < b.targetDenominator ∧
  (∀ k : Fin N, ∀ i, (∑ j, b.matrix i j * b.errors k.castSucc j) +
    b.matrixScale * b.forcing i ≤ b.matrixScale * b.errors k.succ i) ∧
  (∀ i, b.errors (Fin.last N) i * b.targetDenominator ≤
    b.targetNumerator * b.errorScale)

instance {n N : ℕ} (b : IntegerBudget n N) : Decidable b.Valid := by
  unfold IntegerBudget.Valid
  infer_instance

def IntegerBudget.toBudget {n N : ℕ} (b : IntegerBudget n N) : Budget n N where
  matrix := fun i j => (b.matrix i j : ℚ) / b.matrixScale
  forcing := fun i => (b.forcing i : ℚ) / b.errorScale
  errors := fun k i => (b.errors k i : ℚ) / b.errorScale
  target := fun _ => (b.targetNumerator : ℚ) / b.targetDenominator

theorem IntegerBudget.toBudget_valid {n N : ℕ} (b : IntegerBudget n N)
    (h : b.Valid) : b.toBudget.Valid := by
  have hM : (0 : ℚ) < b.matrixScale := by exact_mod_cast h.1
  have hE : (0 : ℚ) < b.errorScale := by exact_mod_cast h.2.1
  have hD : (0 : ℚ) < b.targetDenominator := by exact_mod_cast h.2.2.1
  constructor
  · intro i j
    exact div_nonneg (Nat.cast_nonneg _) hM.le
  constructor
  · intro k i
    have ht : (∑ j, (b.matrix i j : ℚ) * (b.errors k.castSucc j : ℚ)) +
        (b.matrixScale : ℚ) * b.forcing i ≤
        (b.matrixScale : ℚ) * b.errors k.succ i := by exact_mod_cast h.2.2.2.1 k i
    change (∑ j, (b.matrix i j : ℚ) / b.matrixScale *
      ((b.errors k.castSucc j : ℚ) / b.errorScale)) +
      (b.forcing i : ℚ) / b.errorScale ≤ (b.errors k.succ i : ℚ) / b.errorScale
    calc
      _ = ((∑ j, (b.matrix i j : ℚ) * (b.errors k.castSucc j : ℚ)) +
          (b.matrixScale : ℚ) * b.forcing i) / (b.matrixScale * (b.errorScale : ℚ)) := by
        simp_rw [div_mul_div_comm]
        simp_rw [div_eq_mul_inv]
        rw [← Finset.sum_mul]
        field_simp
      _ ≤ ((b.matrixScale : ℚ) * b.errors k.succ i) /
          (b.matrixScale * (b.errorScale : ℚ)) :=
        div_le_div_of_nonneg_right ht (mul_pos hM hE).le
      _ = _ := by field_simp
  · intro i
    change (b.errors (Fin.last N) i : ℚ) / b.errorScale ≤
      (b.targetNumerator : ℚ) / b.targetDenominator
    apply (div_le_div_iff₀ hE hD).mpr
    exact_mod_cast h.2.2.2.2 i

end Risley.UniformRecovery
