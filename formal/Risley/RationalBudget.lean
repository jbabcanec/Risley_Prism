import Risley.UniformRecovery
import Mathlib.Data.Rat.Cast.Order
import Mathlib.Data.Rat.BigOperators
import Mathlib.Tactic.NormNum

namespace Risley.UniformRecovery

open scoped BigOperators

/-- Rational certificate data; every numeric condition is kernel-computable. -/
structure Budget (n N : ℕ) where
  matrix : Matrix (Fin n) (Fin n) ℚ
  forcing : Fin n → ℚ
  errors : Fin (N + 1) → Fin n → ℚ
  target : Fin n → ℚ

def Budget.Valid {n N : ℕ} (b : Budget n N) : Prop :=
  (∀ i j, 0 ≤ b.matrix i j) ∧
  (∀ k : Fin N, ∀ i, (∑ j, b.matrix i j * b.errors k.castSucc j) +
    b.forcing i ≤ b.errors k.succ i) ∧
  (∀ i, b.errors (Fin.last N) i ≤ b.target i)

set_option maxSynthPendingDepth 16 in
instance {n N : ℕ} (b : Budget n N) : Decidable b.Valid := by
  unfold Budget.Valid
  letI : Decidable (∀ i j, (0 : ℚ) ≤ b.matrix i j) :=
    @Nat.decidableForallFin n (fun i => ∀ j : Fin n, (0 : ℚ) ≤ b.matrix i j)
      (fun i => @Nat.decidableForallFin n (fun j => (0 : ℚ) ≤ b.matrix i j)
        (fun j => Rat.instDecidableLe 0 (b.matrix i j)))
  infer_instance

/-- Soundness of a checked finite budget for real errors. Its optical and
rounding premises are explicit and must be supplied by separate proofs. -/
theorem Budget.sound {n N : ℕ} (b : Budget n N) (hb : b.Valid)
    (x : Fin (N + 1) → Vec n) (θ : Vec n)
    (hstart : ∀ i, |x 0 i - θ i| ≤ (b.errors 0 i : ℝ))
    (hstep : ∀ k : Fin N, ∀ i, |x k.succ i - θ i| ≤
      (∑ j, (b.matrix i j : ℝ) * |x k.castSucc j - θ j|) + (b.forcing i : ℝ)) :
    ∀ i, |x (Fin.last N) i - θ i| ≤ (b.target i : ℝ) := by
  have hall : ∀ k : Fin (N + 1), ∀ i, |x k i - θ i| ≤ (b.errors k i : ℝ) := by
    intro k
    refine Fin.induction hstart ?_ k
    intro k ih i
    have hm : ∀ j, (0 : ℝ) ≤ (b.matrix i j : ℝ) := by
      intro j
      exact_mod_cast hb.1 i j
    have ht : (∑ j, (b.matrix i j : ℝ) * (b.errors k.castSucc j : ℝ)) +
        (b.forcing i : ℝ) ≤ (b.errors k.succ i : ℝ) := by
      exact_mod_cast hb.2.1 k i
    apply (hstep k i).trans
    apply le_trans _ ht
    exact add_le_add
      (Finset.sum_le_sum fun j _ => mul_le_mul_of_nonneg_left (ih j) (hm j)) le_rfl
  intro i
  apply (hall (Fin.last N) i).trans
  exact_mod_cast hb.2.2 i

end Risley.UniformRecovery
