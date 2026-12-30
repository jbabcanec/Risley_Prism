import FoldData
import FoldReal
import Mathlib.LinearAlgebra.Matrix.Rank
import Mathlib.LinearAlgebra.FiniteDimensional.Lemmas

/-! Both choices of the quadratic parameter give a Jacobian with
one-dimensional kernel and two distinct transversality tests. -/
noncomputable section
namespace Wedge.Fold
open Wedge.Minor Matrix
set_option maxRecDepth 6000
set_option maxHeartbeats 2000000

theorem toSum (n : ℕ) (f : ℕ → ℝ) :
    sumN n f = ∑ i : Fin n, f i.val := by
  rw [Fin.sum_univ_eq_sum_range]
  induction n with
  | zero => simp [sumN]
  | succ n ih => rw [sumN, ih, Finset.sum_range_succ]

abbrev Idx := Fin 18

def jac (t : ℝ) : Matrix Idx Idx ℝ := Matrix.of fun i j => val t (J i j)
def aux (t : ℝ) : Matrix Idx Idx ℝ := Matrix.of fun i j => val t (T i j)
def right (t : ℝ) (i : Idx) : ℝ := val t (R i)
def left (t : ℝ) (i : Idx) : ℝ := val t (L i)

variable {t : ℝ} (ht : t*t = (disc:ℝ))
include ht

theorem rNull : (jac t).mulVec (right t) = 0 := by
  funext i
  have h := List.all_eq_true.mp checkedK i.val (List.mem_range.mpr i.isLt)
  have e := congrArg (val t) (of_decide_eq_true (Bool.and_eq_true_iff.mp h).1)
  rw [vtotal,toSum,vz] at e
  simp only [vm t ht] at e
  exact e

theorem lNull : vecMul (left t) (jac t) = 0 := by
  funext i
  have h := List.all_eq_true.mp checkedK i.val (List.mem_range.mpr i.isLt)
  have e := congrArg (val t) (of_decide_eq_true (Bool.and_eq_true_iff.mp h).2)
  rw [vtotal,toSum,vz] at e
  simp only [vm t ht] at e
  exact e

theorem inverse (i j : Idx) :
    (aux t * jac t) i j =
      (if i = j then (pivot:ℝ) else 0) - (if j = 16 then right t i else 0) := by
  have h := List.all_eq_true.mp checkedT i.val (List.mem_range.mpr i.isLt)
  have k := List.all_eq_true.mp h j.val (List.mem_range.mpr j.isLt)
  have e := congrArg (val t) (of_decide_eq_true k)
  rw [vtotal,toSum,vs] at e
  simp only [vm t ht,apply_ite (val t),vz,vi,← Fin.ext_iff] at e
  by_cases h16 : j = 16
  · have e16 : j.val = 16 := by rw [h16]; rfl
    rw [if_pos h16]
    rw [if_pos e16] at e
    exact e
  · have e16 : j.val ≠ 16 := fun h => h16 (Fin.ext h)
    rw [if_neg h16]
    rw [if_neg e16] at e
    exact e

omit ht in
theorem pivot_ne (t : ℝ) : right t 16 ≠ 0 := by
  have h : (pivot:ℝ) ≠ 0 := by exact_mod_cast checkedS.2.1
  change val t (R 16) ≠ 0
  rwa [checkedS.1,vi]

theorem kernel_line (x : Idx → ℝ) (h : (jac t).mulVec x = 0) :
    x = (x 16 / (pivot:ℝ)) • right t := by
  have hp : (pivot:ℝ) ≠ 0 := by exact_mod_cast checkedS.2.1
  have recov : (aux t * jac t).mulVec x = 0 := by rw [← mulVec_mulVec,h,mulVec_zero]
  funext i
  have c := congrFun recov i
  simp only [mulVec,dotProduct,inverse ht,sub_mul,ite_mul,zero_mul,Finset.sum_sub_distrib,
    Finset.sum_ite_eq,Finset.sum_ite_eq',Finset.mem_univ,if_true,Pi.zero_apply] at c
  rw [Pi.smul_apply,smul_eq_mul]
  field_simp
  linarith

theorem line_rank : (jac t).rank = 17 := by
  have nz : right t ≠ 0 := fun e => pivot_ne t (congrFun e 16)
  have eq : LinearMap.ker (jac t).mulVecLin = Submodule.span ℝ {right t} := by
    apply le_antisymm
    · intro x hx
      rw [Submodule.mem_span_singleton]
      exact ⟨_,(kernel_line ht x hx).symm⟩
    · exact Submodule.span_le.mpr (Set.singleton_subset_iff.mpr (rNull ht))
  have rr := LinearMap.finrank_range_add_finrank_ker (jac t).mulVecLin
  rw [eq,finrank_span_singleton nz,Module.finrank_pi,Fintype.card_fin] at rr
  change Module.finrank ℝ (LinearMap.range (jac t).mulVecLin) = 17
  omega

def bend (t : ℝ) (i : Idx) := ∑ j : Fin 12, val t (W i j)*val t (H j)
def slope (i j : Idx) := ((J i j).b:ℝ)

theorem transverse : left t ⬝ᵥ bend t ≠ 0 := by
  have nz := vne t ht second checkedS.2.2.1
  simp only [second, vtotal, vm t ht, toSum] at nz
  exact nz

theorem crosses : left t ⬝ᵥ (Matrix.of slope).mulVec (right t) ≠ 0 := by
  have nz := vne t ht crossing checkedS.2.2.2
  simp only [crossing, vtotal, vm t ht, vi, toSum] at nz
  exact nz

#print axioms line_rank
#print axioms transverse
#print axioms crosses
end Wedge.Fold
