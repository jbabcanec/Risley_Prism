import PhysicalFoldTarget
noncomputable section
open Filter Topology Real
namespace Wedge.Fold.Physical.SeriesCheck
open Wedge.AnalyticOptics Wedge.Minor
set_option maxHeartbeats 3000000
set_option maxRecDepth 6000

def rat (p : Fr) := (p.num : ℝ) / p.den

theorem evaluate (t : ℝ) (p : Fr) : value t (lift p) = rat p := by
  simp [value,lift,vi,rat]

@[simp] theorem integer (m : ℤ) : rat (Fr.z m) = m := by simp [rat,Fr.z]

@[simp] theorem negative (p : Fr) : rat (-p) = -rat p := by
  change ((-p.num : ℤ) : ℝ) / p.den = -(p.num / (p.den : ℝ))
  rw [Int.cast_neg,neg_div]

theorem multiply (p q : Fr) : rat (p*q) = rat p * rat q := by
  change ((p.num*q.num : ℤ) : ℝ) / ((p.den*q.den : ℤ) : ℝ) = _
  rw [Int.cast_mul,Int.cast_mul,rat,rat,div_mul_div_comm]

theorem add (p q : Fr) (a : p.den ≠ 0) (b : q.den ≠ 0) : rat (p+q) = rat p + rat q := by
  change ((p.num*q.den+q.num*p.den : ℤ) : ℝ) / ((p.den*q.den : ℤ) : ℝ) = _
  have u : (p.den : ℝ) ≠ 0 := by exact_mod_cast a
  have v : (q.den : ℝ) ≠ 0 := by exact_mod_cast b
  simp only [Int.cast_mul,Int.cast_add,rat]
  field_simp

theorem denom_mul {p q : Fr} (a : p.den ≠ 0) (b : q.den ≠ 0) : (p*q).den ≠ 0 :=
  mul_ne_zero a b

theorem spin_denom (j k : ℕ) : (spin j k).1.den ≠ 0 ∧ (spin j k).2.den ≠ 0 := by
  induction k with
  | zero => exact ⟨one_ne_zero,one_ne_zero⟩
  | succ k h =>
    have a : (k:ℤ)+1 ≠ 0 := by omega
    exact ⟨mul_ne_zero a h.2,mul_ne_zero a h.1⟩

theorem wave_denom (a k i : ℕ) : (wave a k i).den ≠ 0 := by
  unfold wave
  split
  · exact mul_ne_zero (spin_denom i k).1 (mul_ne_zero (by decide : (10:ℤ) ≠ 0)
      (spin_denom i k).2)
  · exact mul_ne_zero (spin_denom i k).2 (mul_ne_zero (by decide : (10:ℤ) ≠ 0)
      (spin_denom i k).1)

theorem conv_denom (a k i j n : ℕ) : (conv a k i j n).den ≠ 0 := by
  induction n with
  | zero => exact one_ne_zero
  | succ n h => exact mul_ne_zero h (mul_ne_zero (wave_denom a n i) (wave_denom 0 (k-n) j))

theorem conv_eval (a k i j n : ℕ) : rat (conv a k i j n) =
    ∑ m ∈ Finset.range n, rat (wave a m i) * rat (wave 0 (k-m) j) := by
  induction n with
  | zero => simp [conv]
  | succ n h =>
    rw [conv,add _ _ (conv_denom a k i j n) (denom_mul (wave_denom a n i) (wave_denom 0 (k-n) j)),
      multiply,h,Finset.sum_range_succ]

#print axioms evaluate
#print axioms spin_denom
#print axioms wave_denom
#print axioms conv_eval
end Wedge.Fold.Physical.SeriesCheck
