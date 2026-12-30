import Risley.OpticalRecovery

/-! End-to-end soundness of the finite optical recovery certificate format.
No derivative, mean-value, floating-point, or elementary-function oracle is
assumed. A concrete instance must supply all finite enclosure proofs and all
numerical checks. The physical assumptions are membership in the declared
hardware box and a componentwise measurement error allowance. -/
namespace Risley.CertifiedRecovery
open Risley.OpticalExpr Risley.OpticalEnclosure Risley.RationalEnclosure
open Risley.UniformRecovery Risley.OpticalRecovery
open scoped BigOperators

structure Data (n m N : ℕ) where
  box : Fin n → Ball
  expressions : Fin m → Expr n
  values : Fin m → Ball
  gradient : Fin m → Fin n → Ball
  pointGradient : Fin m → Fin n → Ball
  hessian : Fin m → Fin n → Fin n → Ball
  preconditioner : Matrix (Fin n) (Fin m) ℚ
  budget : Budget n N
  noise : ℚ
  rounding : Fin n → ℚ

structure Valid {n m N : ℕ} (d : Data n m N) : Prop where
  radii : ∀ i, 0 ≤ (d.box i).rad
  optical : ∀ a, Certified d.box (d.expressions a) (d.values a)
  gradient : ∀ a j, Certified d.box ((d.expressions a).diff j) (d.gradient a j)
  pointGradient : ∀ a j, Certified (pointBox d.box)
    ((d.expressions a).diff j) (d.pointGradient a j)
  hessian : ∀ a j k, Certified d.box (((d.expressions a).diff j).diff k) (d.hessian a j k)
  matrix : ∀ i j, slopeBound d.box d.preconditioner d.pointGradient d.hessian i j ≤
    d.budget.matrix i j
  initial : ∀ i, (d.box i).rad ≤ d.budget.errors 0 i
  forcing : ∀ i, (∑ a, |d.preconditioner i a|) * d.noise + d.rounding i ≤ d.budget.forcing i
  budget : d.budget.Valid

theorem Valid.secant {n m N : ℕ} {d : Data n m N} (h : Valid d)
    (x y : Vec n) (hx : x ∈ Domain d.box) (hy : y ∈ Domain d.box) :
    ∀ i, |correction (forward d.expressions) (fun i a => (d.preconditioner i a : ℝ)) x i -
      correction (forward d.expressions) (fun i a => (d.preconditioner i a : ℝ)) y i| ≤
      ∑ j, (d.budget.matrix i j : ℝ) * |x j-y j| := by
  apply optical_secant d.box d.expressions d.values h.optical
    (fun i a => (d.preconditioner i a : ℝ)) (fun i j => (d.budget.matrix i j : ℝ))
    ?_ x y hx hy
  intro z hz i j
  apply (optical_matrix_bound d.box h.radii d.expressions d.gradient d.pointGradient d.hessian
    h.gradient h.pointGradient h.hessian d.preconditioner z hz i j).trans
  exact_mod_cast h.matrix i j

/-- Every computed trajectory satisfying the checked step-rounding allowance
is within the target of every compatible hardware vector in the entire box. -/
theorem Valid.recovery {n m N : ℕ} {d : Data n m N} (h : Valid d)
    (x : Fin (N+1) → Vec n) (y : Vec m) (θ : Vec n)
    (htruth : θ ∈ Domain d.box)
    (hnoise : ∀ a, |y a - forward d.expressions θ a| ≤ (d.noise : ℝ))
    (hstart : x 0 = center d.box)
    (hmem : ∀ k, x k ∈ Domain d.box)
    (hround : ∀ k : Fin N, ∀ i,
      |x k.succ i - step (lower d.box) (upper d.box) (forward d.expressions)
        (fun i a => (d.preconditioner i a : ℝ)) y (x k.castSucc) i| ≤ (d.rounding i : ℝ)) :
    ∀ i, |x (Fin.last N) i - θ i| ≤ (d.budget.target i : ℝ) := by
  apply d.budget.sound h.budget x θ
  · intro i
    rw [hstart, abs_sub_comm]
    exact (htruth i).trans (by exact_mod_cast h.initial i)
  · intro k i
    have ht := computed_step_error (lower d.box) (upper d.box) (forward d.expressions)
      (fun i a => (d.preconditioner i a : ℝ)) (fun i j => (d.budget.matrix i j : ℝ))
      y (x k.castSucc) θ (x k.succ) (fun i => (d.rounding i : ℝ)) (d.noise : ℝ)
      ((domain_iff d.box θ).mp htruth) hnoise (h.secant _ _ (hmem _) htruth) (hround k) i
    have hf : (∑ a, |(d.preconditioner i a : ℝ)|) * (d.noise : ℝ) +
        (d.rounding i : ℝ) ≤ (d.budget.forcing i : ℝ) := by exact_mod_cast h.forcing i
    linarith

/-- The exact projected algorithm, started at the declared nominal hardware. -/
noncomputable def run {n m N : ℕ} (d : Data n m N) (y : Vec m) : ℕ → Vec n
  | 0 => center d.box
  | k+1 => step (lower d.box) (upper d.box) (forward d.expressions)
      (fun i a => (d.preconditioner i a : ℝ)) y (run d y k)

theorem Valid.run_mem {n m N : ℕ} {d : Data n m N} (h : Valid d)
    (y : Vec m) (k : ℕ) : run d y k ∈ Domain d.box := by
  cases k with
  | zero => exact center_mem d.box h.radii
  | succ k =>
    apply (domain_iff d.box _).mpr
    apply step_mem
    intro i
    have hr : (0 : ℝ) ≤ (d.box i).rad := by exact_mod_cast h.radii i
    dsimp [lower, upper]
    linarith

/-- Deterministic finite accuracy of the explicitly defined optical inverse.
This quantifies over every truth and every bounded noise vector, not trials. -/
theorem Valid.exact_recovery {n m N : ℕ} {d : Data n m N} (h : Valid d)
    (hq : ∀ i, 0 ≤ d.rounding i) (y : Vec m) (θ : Vec n)
    (htruth : θ ∈ Domain d.box)
    (hnoise : ∀ a, |y a - forward d.expressions θ a| ≤ (d.noise : ℝ)) :
    ∀ i, |run d y N i - θ i| ≤ (d.budget.target i : ℝ) := by
  apply h.recovery (fun k => run d y k.val) y θ htruth hnoise rfl
    (fun k => h.run_mem y k.val)
  intro k i
  simp only [Fin.val_succ, Fin.val_castSucc, run, sub_self, abs_zero]
  exact_mod_cast hq i

#print axioms Valid.exact_recovery
end Risley.CertifiedRecovery
