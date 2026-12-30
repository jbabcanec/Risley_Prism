import Ranks
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-! Exact transfer of the unreduced rank-certificate fractions to ℝ.
The denominator and value lemmas below work at every natural index.
No comparison of floating-point values or decimal numerals is involved. -/
noncomputable section
namespace Wedge.Minor
namespace Fr
variable (a b : Fr)

theorem num_add : (a+b).num=a.num*b.den+b.num*a.den := rfl
theorem num_div : (a/b).num=a.num*b.den*b.den := rfl

@[simp] theorem den_z (k : ℤ) : (z k).den=1 := rfl
@[simp] theorem den_neg : (-a).den=a.den := rfl
@[simp] theorem den_add : (a+b).den=a.den*b.den := rfl
@[simp] theorem den_sub : (a-b).den=a.den*b.den := rfl
@[simp] theorem den_mul : (a*b).den=a.den*b.den := rfl
@[simp] theorem den_div : (a/b).den=a.den*b.num*b.den := rfl

@[simp] theorem value_z (k : ℤ) : ((z k).value : ℝ)=(k:ℝ) := by
  change (k:ℝ)/(1:ℤ)=(k:ℝ)
  simp

theorem value_neg : ((-a).value : ℝ) = -(a.value : ℝ) := by
  change ((-a.num:ℤ):ℝ)/(a.den:ℝ) = -((a.num:ℝ)/(a.den:ℝ))
  rw [Int.cast_neg,neg_div]

theorem value_mul : ((a*b).value : ℝ) = (a.value : ℝ)*b.value := by
  change ((a.num*b.num:ℤ):ℝ)/((a.den*b.den:ℤ):ℝ) =
    ((a.num:ℝ)/a.den)*((b.num:ℝ)/b.den)
  rw [Int.cast_mul,Int.cast_mul,div_mul_div_comm]

theorem value_add (ha : a.den ≠ 0) (hb : b.den ≠ 0) :
    ((a+b).value : ℝ) = (a.value : ℝ)+b.value := by
  change ((a.num*b.den+b.num*a.den:ℤ):ℝ)/((a.den*b.den:ℤ):ℝ) =
    (a.num:ℝ)/a.den+(b.num:ℝ)/b.den
  have x : (a.den:ℝ) ≠ 0 := Int.cast_ne_zero.mpr ha
  have y : (b.den:ℝ) ≠ 0 := Int.cast_ne_zero.mpr hb
  rw [Int.cast_add,Int.cast_mul,Int.cast_mul,Int.cast_mul,div_add_div _ _ x y]
  ring

theorem value_sub (ha : a.den ≠ 0) (hb : b.den ≠ 0) :
    ((a-b).value : ℝ) = (a.value : ℝ)-b.value := by
  change ((a+(-b)).value : ℝ) = _
  rw [value_add a (-b) ha hb,value_neg,sub_eq_add_neg]

theorem value_div (hb : b.den ≠ 0) :
    ((a/b).value : ℝ) = (a.value : ℝ)/b.value := by
  change ((a.num*b.den*b.den:ℤ):ℝ)/((a.den*b.num*b.den:ℤ):ℝ) =
    ((a.num:ℝ)/a.den)/((b.num:ℝ)/b.den)
  simp only [Int.cast_mul]
  rw [mul_div_mul_right _ _ (Int.cast_ne_zero.mpr hb)]
  simp only [div_eq_mul_inv,mul_inv,inv_inv]
  ring

theorem num_ne_of_value_ne (h : (a.value : ℝ) ≠ 0) : a.num ≠ 0 := by
  intro z
  apply h
  unfold value
  rw [z,Int.cast_zero,zero_div]

theorem div_den_ne (ha : a.den ≠ 0) (hb : b.den ≠ 0) (nb : b.num ≠ 0) :
    (a/b).den ≠ 0 := by
  rw [den_div]
  exact mul_ne_zero (mul_ne_zero ha nb) hb
end Fr
open Fr

theorem index_value (j : ℕ) :
    ((index j).value : ℝ) = if j=0 then 4/3 else if j=1 then 7/5 else 3/2 := by
  unfold index
  split_ifs <;> norm_num [Fr.value]

theorem index_den_pos (j : ℕ) : 0 < (index j).den := by
  unfold index
  split_ifs <;> decide

theorem index_num_pos (j : ℕ) : 0 < (index j).num := by
  unfold index
  split_ifs <;> decide

theorem contrast_num_pos (j : ℕ) : 0 < (index j-z 1).num := by
  unfold index
  split_ifs <;> decide

theorem index_den (j : ℕ) : (index j).den ≠ 0 := (index_den_pos j).ne'
theorem index_num (j : ℕ) : (index j).num ≠ 0 := (index_num_pos j).ne'
theorem contrast_den (j : ℕ) : (index j-z 1).den ≠ 0 := by simp [index_den]
theorem contrast_num (j : ℕ) : (index j-z 1).num ≠ 0 := (contrast_num_pos j).ne'

theorem lever_den_pos (j : ℕ) : 0 < (lever j).den := by
  unfold lever
  split_ifs <;> simp only [den_add,den_z] <;> decide

theorem lever_num_pos (j : ℕ) : 0 < (lever j).num := by
  by_cases a : j=0
  · subst j; decide
  by_cases b : j=1
  · subst j; decide
  unfold lever
  rw [Nat.sub_eq_zero_of_le (show 2 ≤ j by omega),if_neg (show ¬j<1 by omega),
    if_neg (show ¬j<2 by omega)]
  decide

theorem lever_den (j : ℕ) : (lever j).den ≠ 0 := (lever_den_pos j).ne'
theorem lever_num (j : ℕ) : (lever j).num ≠ 0 := (lever_num_pos j).ne'

theorem rot_den_pos (t : ℤ) (k : ℕ) : 0 < (rot t k).den := by
  induction k with
  | zero => exact Int.zero_lt_one
  | succ k ih =>
    change 0 < (t*t+1)*(rot t k).den
    exact mul_pos (add_pos_of_nonneg_of_pos (mul_self_nonneg t) Int.zero_lt_one) ih

theorem cosK_den_pos (k j : ℕ) : 0 < (cosK k j).den := rot_den_pos _ _
theorem sinK_den_pos (k j : ℕ) : 0 < (sinK k j).den := rot_den_pos _ _
theorem cosK_den (k j : ℕ) : (cosK k j).den ≠ 0 := (cosK_den_pos k j).ne'
theorem sinK_den (k j : ℕ) : (sinK k j).den ≠ 0 := (sinK_den_pos k j).ne'

end Wedge.Minor

namespace Wedge.Minor
open Fr

theorem index_sq_num (a : ℕ) : (index a * index a).num ≠ 0 :=
  mul_ne_zero (index_num a) (index_num a)

theorem index_sq_den (a : ℕ) : (index a * index a).den ≠ 0 :=
  mul_ne_zero (index_den a) (index_den a)

theorem dlog_den (a j : ℕ) : (dlog a j).den ≠ 0 := by
  unfold dlog
  apply div_den_ne _ _ _ (lever_den j) (lever_num j)
  split_ifs <;> simp [index_sq_num,index_den]

theorem dc_den (a i j : ℕ) : (dc a i j).den ≠ 0 := by
  have left : ((index j-z 1)*lever j*lever j).num ≠ 0 :=
    mul_ne_zero (mul_ne_zero (contrast_num j) (lever_num j)) (lever_num j)
  have right : (lever i*index j*lever j).num ≠ 0 :=
    mul_ne_zero (mul_ne_zero (lever_num i) (index_num j)) (lever_num j)
  unfold dc
  dsimp only
  split_ifs <;>
    simp [left,right,contrast_num,dlog_den,index_num,index_den,lever_den]

theorem lever_value (j : ℕ) :
    ((lever j).value : ℝ) =
      100 + 6 * ((2-j : ℕ):ℝ) +
      (if j<1 then 3 / (index 1).value else 0) +
      (if j<2 then 3 / (index 2).value else 0) := by
  by_cases a : j=0
  · subst j; norm_num [lever,Fr.value,z,index,num_add,num_div]
  by_cases b : j=1
  · subst j; norm_num [lever,Fr.value,z,index,num_add,num_div]
  unfold lever
  rw [Nat.sub_eq_zero_of_le (show 2 ≤ j by omega),if_neg (show ¬j<1 by omega),
    if_neg (show ¬j<2 by omega),if_neg (show ¬j<1 by omega),if_neg (show ¬j<2 by omega)]
  norm_num [Fr.value,z,num_add]

theorem dlog_value (a j : ℕ) :
    ((dlog a j).value : ℝ) =
      (if a=4 then 1 else if a=3 then ((2-j : ℕ):ℝ)
       else if j<a then -(3 / ((index a).value * (index a).value)) else 0) /
        (lever j).value := by
  unfold dlog
  rw [value_div _ _ (lever_den j)]
  split_ifs <;> simp [value_neg,value_div _ _ (index_sq_den a),value_mul]

theorem dc_value (a i j : ℕ) :
    ((dc a i j).value : ℝ) =
      let n := ((index j).value : ℝ)
      let l := ((lever j).value : ℝ)
      let δ : ℝ := if a=j then 1 else 0
      if i=j then (-(δ/(n-1)) - 2*(dlog a j).value) / ((n-1)*l*l)
      else (-(dlog a i).value - δ/n - (dlog a j).value) / ((lever i).value*n*l) := by
  have delta : (if a=j then z 1 else z 0).den ≠ 0 := by split <;> decide
  have deltaVal : ((if a=j then z 1 else z 0).value : ℝ) = if a=j then 1 else 0 := by
    split <;> simp
  have z1 : (z 1).den ≠ 0 := by decide
  unfold dc
  dsimp only
  split
  · rw [value_div, value_sub, value_neg, value_div, value_mul, value_mul, value_mul,
      value_sub _ _ (index_den j) z1,deltaVal,value_z,value_z]
    all_goals simp [contrast_num,index_den,lever_den,dlog_den,delta]
  · rw [value_div,value_sub,value_sub,value_neg,value_div,deltaVal,value_mul,value_mul]
    all_goals simp [index_num,index_den,lever_den,dlog_den,delta]

#print axioms Fr.value_add
#print axioms Fr.value_sub
#print axioms Fr.value_mul
#print axioms Fr.value_div
#print axioms Fr.value_neg
#print axioms Fr.value_z
#print axioms rot_den_pos
#print axioms index_value
#print axioms lever_value
#print axioms dlog_den
#print axioms dlog_value
#print axioms dc_den
#print axioms dc_value
end Wedge.Minor
