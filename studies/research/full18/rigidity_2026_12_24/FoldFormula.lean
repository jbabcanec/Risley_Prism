import FoldKernel
import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Analysis.Calculus.Deriv.Mul

/-! Link the scaled system and both scalar tests directly to the
coefficient formulas of the order-eight Taylor expansion. -/
noncomputable section
namespace Wedge.Fold
open Wedge.Minor Matrix
set_option maxRecDepth 5000
set_option maxHeartbeats 1800000

theorem weightFlat :
    (List.range 18).all (fun i => (List.range 12).all fun j => decide ((W i j).b = 0)) = true := by
  decide +kernel

theorem flatMul (t : ℝ) (p q : Co) (h : p.b = 0 ∨ q.b = 0) :
    val t (p*q) = val t p * val t q := by
  change ((p.a*q.a+disc*p.b*q.b : Int) : ℝ) + ((p.a*q.b+p.b*q.a : Int) : ℝ)*t = _
  rcases h with e | e <;> simp [val,e] <;> ring

theorem matched (t : ℝ) {q : Q} {v : Co} {d : Int}
    (ok : matchQ q v d = true) :
    q.den ≠ 0 ∧ d ≠ 0 ∧ val t v = value t q * d := by
  simp only [matchQ,Bool.and_eq_true,bne_iff_ne,decide_eq_true_eq] at ok
  have h := congrArg (val t) ok.2
  rw [flatMul _ _ _ (.inr rfl),flatMul _ _ _ (.inr rfl),vi,vi] at h
  have den : (q.den : ℝ) ≠ 0 := by exact_mod_cast ok.1.1
  refine ⟨ok.1.1,ok.1.2,?_⟩
  rw [value,div_mul_eq_mul_div,h,mul_div_cancel_right₀ _ den]

def raw (t : ℝ) : Matrix Idx Idx ℝ :=
  Matrix.of fun i j => if j.val < 11 then value t (lift (linear i j))
    else ∑ k : Fin 12, value t (lift (weight i k)) * value t (dCoeff k (j.val-11))

def secondVector (t : ℝ) (i : Idx) :=
  ∑ k : Fin 12, value t (lift (weight i k)) * value t (ddCoeff R k)

theorem scales : ws ≠ 0 ∧ ds ≠ 0 ∧ js ≠ 0 ∧ hs ≠ 0 := by decide +kernel

theorem wAt (t : ℝ) (i : Idx) (k : Fin 12) :
    val t (W i k) = value t (lift (weight i k)) * ws := by
  have w := List.all_eq_true.mp checkedW i.val (List.mem_range.mpr i.isLt)
  exact (matched t (List.all_eq_true.mp w k.val (List.mem_range.mpr k.isLt))).2.2

theorem hAt (t : ℝ) : bend t = ((ws:ℝ)*hs) • secondVector t := by
  funext i
  simp only [bend,Pi.smul_apply,smul_eq_mul,secondVector,Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro k _
  have h := List.all_eq_true.mp checkedH k.val (List.mem_range.mpr k.isLt)
  rw [wAt, (matched t h).2.2]
  ring

theorem jAt (t : ℝ) : jac t = (js:ℝ) • raw t := by
  ext i j
  have w := List.all_eq_true.mp checkedJ i.val (List.mem_range.mpr i.isLt)
  have e := (matched t (List.all_eq_true.mp w j.val (List.mem_range.mpr j.isLt))).2.2
  simp only [jac,raw,Matrix.of_apply,Matrix.smul_apply,smul_eq_mul,e]
  by_cases hj : j.val < 11
  · simp only [if_pos hj,mul_comm]
  rw [if_neg hj,if_neg hj,mul_comm]
  congr 1
  rw [value,vtotal,toSum,Int.cast_mul,div_eq_mul_inv,Finset.sum_mul]
  apply Finset.sum_congr rfl
  intro k _
  have fw := List.all_eq_true.mp weightFlat i.val (List.mem_range.mpr i.isLt)
  have flat := of_decide_eq_true (List.all_eq_true.mp fw k.val (List.mem_range.mpr k.isLt))
  have d := List.all_eq_true.mp checkedD k.val (List.mem_range.mpr k.isLt)
  have m := (matched t (List.all_eq_true.mp d (j.val-11)
    (List.mem_range.mpr (by omega)))).2.2
  rw [flatMul _ _ _ (Or.inl flat), wAt,m]
  have ns : (ws:ℝ) ≠ 0 := by exact_mod_cast scales.1
  have nd : (ds:ℝ) ≠ 0 := by exact_mod_cast scales.2.1
  rw [mul_mul_mul_comm, mul_assoc _ ((ws:ℝ)*ds),mul_inv_cancel₀ (mul_ne_zero ns nd),mul_one]

theorem jac_deriv (t : ℝ) (i j : Idx) :
    HasDerivAt (fun x => jac x i j) (slope i j) t := by
  simpa only [jac,val,Matrix.of_apply,slope,mul_one] using
    (((hasDerivAt_id' t).const_mul ((J i j).b : ℝ)).const_add ((J i j).a:ℝ))

theorem hessian_test {t : ℝ} (ht : t*t = (disc:ℝ)) :
    left t ⬝ᵥ secondVector t ≠ 0 := by
  have h := transverse ht
  rw [hAt,dotProduct_smul] at h
  exact right_ne_zero_of_mul h

#print axioms jAt
#print axioms hAt
#print axioms jac_deriv
#print axioms hessian_test
end Wedge.Fold
