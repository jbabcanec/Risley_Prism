import PolyBase

/-! Fraction-free elimination in the last variable. The quotient is unnecessary.
We only track the zero relation, away from the leading-coefficient zero set. -/
noncomputable section
namespace Wedge.Local
open Set Filter Topology
open scoped BigOperators
set_option maxHeartbeats 2000000
set_option maxRecDepth 4000
variable {E : Type} [NormedAddCommGroup E] [NormedSpace ℝ E]
variable {p : E} {T : E → ℝ}


namespace Vertical

theorem reduce_step {a b : ℕ → E → ℝ} (ha : AtBase p a) (hb : AtBase p b)
    (d k : ℕ) :
    ∃ c, AtBase p c ∧ ∀ x z, poly a (d+1) x z = 0 →
      poly c (k+d) x z = a d x * poly b (k+d+1) x z := by
  let c (i : ℕ) (x : E) :=
    a d x * b i x - b (k+d) x * (if k ≤ i then a (i-k) x else 0)
  refine ⟨c,?_,?_⟩
  · intro i
    by_cases u : k ≤ i
    · simp only [c, if_pos u]
      exact ((ha d).mul (hb i)).sub ((hb (k+d)).mul (ha (i-k)))
    · simp only [c, if_neg u, mul_zero, sub_zero]
      exact (ha d).mul (hb i)
  intro x z hz
  have h : poly c (k+d+1) x z =
      a d x * poly b (k+d+1) x z - b (k+d) x * (z ^ k * poly a (d+1) x z) := by
    rw [← shift, ← Nat.add_assoc, poly, poly, Finset.mul_sum, Finset.mul_sum,
      ← Finset.sum_sub_distrib]
    apply Finset.sum_congr rfl
    intro i _
    dsimp only [c]
    ring
  rw [hz, mul_zero, mul_zero, sub_zero] at h
  have top : c (k+d) x = 0 := by
    dsimp only [c]
    rw [if_pos (Nat.le_add_right k d),Nat.add_sub_cancel_left]
    ring
  conv_lhs at h => rw [poly, Finset.sum_range_succ, top, zero_mul, add_zero]
  exact h

theorem reduce {a : ℕ → E → ℝ} (ha : AtBase p a) (d n : ℕ)
    (b : ℕ → E → ℝ) (hb : AtBase p b) :
    ∃ j ≤ d, ∃ c, AtBase p c ∧ ∀ x z, a d x ≠ 0 → poly a (d+1) x z = 0 →
      (poly b n x z = 0 ↔ poly c j x z = 0) := by
  induction n generalizing b with
  | zero => exact ⟨0, Nat.zero_le _, b,hb,fun _ _ _ _ => Iff.rfl⟩
  | succ n ih =>
    by_cases hd : n+1 ≤ d
    · exact ⟨_,hd,b,hb,fun _ _ _ _ => Iff.rfl⟩
    obtain ⟨k,rfl⟩ : ∃ k, n = k+d := ⟨n-d,by omega⟩
    obtain ⟨r,hr,step⟩ := reduce_step ha hb d k
    obtain ⟨j,hj,c,hc,e⟩ := ih r hr
    refine ⟨j,hj,c,hc,?_⟩
    intro x z u v
    rw [← e x z u v,step x z v,mul_eq_zero,or_iff_right u]

#print axioms reduce_step
#print axioms reduce
end Vertical
end Wedge.Local
