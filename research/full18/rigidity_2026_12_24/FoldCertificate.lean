import FoldFormula

/-! Simultaneous real certificate for the coefficient matrix and the
two contractions. The formulas are the input to this result. Identifying
them with derivatives of a continued physical map is a separate step. -/
noncomputable section
namespace Wedge.Fold
open Matrix
set_option maxHeartbeats 1500000

theorem raw_null {t : ℝ} (x : Idx → ℝ) :
    (raw t).mulVec x = 0 ↔ (jac t).mulVec x = 0 := by
  have n : (js:ℝ) ≠ 0 := by exact_mod_cast scales.2.2.1
  rw [jAt, Matrix.smul_mulVec]
  simp only [smul_eq_zero,n,false_or]

theorem raw_rank {t : ℝ} (ht : t*t = (disc:ℝ)) :
    (raw t).rank = 17 := by
  have eq : LinearMap.ker (raw t).mulVecLin = LinearMap.ker (jac t).mulVecLin := by
    ext x
    exact raw_null _
  have r₁ := LinearMap.finrank_range_add_finrank_ker (raw t).mulVecLin
  have r₂ := LinearMap.finrank_range_add_finrank_ker (jac t).mulVecLin
  rw [eq] at r₁
  rw [← line_rank ht]
  exact Nat.add_right_cancel (r₁.trans r₂.symm)

structure Certified (t : ℝ) : Prop where
  realRoot : t*t = (disc:ℝ)
  positiveRoot : 0 < value t u
  root : (A : ℝ)*value t u^2 + B*value t u + C = 0
  simpleRoot : 2*(A : ℝ)*value t u + B ≠ 0
  rank : (raw t).rank = 17
  rightLine : (raw t).mulVec (right t) = 0
  leftLine : vecMul (left t) (raw t) = 0
  beam : right t 16 ≠ 0
  secondOrder : left t ⬝ᵥ secondVector t ≠ 0
  derivative : ∀ i j : Idx, HasDerivAt (fun s => (js:ℝ)*raw s i j) (slope i j) t
  crossing : left t ⬝ᵥ (Matrix.of slope).mulVec (right t) ≠ 0

theorem certificate {t : ℝ} (ht : t*t = (disc:ℝ)) : Certified t := by
  obtain ⟨p,e,d⟩ := roots t ht
  refine ⟨ht,p,e,d,raw_rank ht,(raw_null _).mpr (rNull ht),?_,pivot_ne _,hessian_test ht,
    ?_,crosses ht⟩
  · have h := lNull ht
    have n : (js:ℝ) ≠ 0 := by exact_mod_cast scales.2.2.1
    rw [jAt,Matrix.vecMul_smul] at h
    simpa only [smul_eq_zero,n,false_or] using h
  · intro i j
    have h := jac_deriv t i j
    simpa only [jAt,Matrix.smul_apply,smul_eq_mul] using h

theorem two_folds : ∃ s t : ℝ, value s u ≠ value t u ∧ Certified s ∧ Certified t := by
  obtain ⟨s,t,a,b,n⟩ := two_roots
  exact ⟨s,t,n,certificate a,certificate b⟩

#print axioms raw_rank
#print axioms certificate
#print axioms two_folds
end Wedge.Fold
