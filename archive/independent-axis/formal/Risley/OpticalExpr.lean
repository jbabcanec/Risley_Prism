import Risley.DerivativeBridge
import Mathlib.Analysis.SpecialFunctions.Sqrt
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Deriv
import Mathlib.Analysis.Calculus.Deriv.Inv
import Mathlib.Analysis.Real.Pi.Bounds
import Mathlib.Algebra.BigOperators.Pi

/-! Mathematical expressions and their exact derivatives. This language covers
the strict transmitted-branch prism transfer. It does not model floating-point
clamps, which are not part of the mathematical forward map. -/

namespace Risley.OpticalExpr

open Risley.UniformRecovery
open scoped BigOperators

inductive Expr (n : ℕ) where
  | rat : ℚ → Expr n
  | pi : Expr n
  | var : Fin n → Expr n
  | add : Expr n → Expr n → Expr n
  | neg : Expr n → Expr n
  | mul : Expr n → Expr n → Expr n
  | inv : Expr n → Expr n
  | sqrt : Expr n → Expr n
  | sin : Expr n → Expr n
  | cos : Expr n → Expr n

noncomputable def Expr.eval {n : ℕ} : Expr n → Vec n → ℝ
  | .rat q, _ => q
  | .pi, _ => Real.pi
  | .var i, x => x i
  | .add a b, x => a.eval x + b.eval x
  | .neg a, x => -a.eval x
  | .mul a b, x => a.eval x * b.eval x
  | .inv a, x => (a.eval x)⁻¹
  | .sqrt a, x => Real.sqrt (a.eval x)
  | .sin a, x => Real.sin (a.eval x)
  | .cos a, x => Real.cos (a.eval x)

def Expr.Guard {n : ℕ} : Expr n → Vec n → Prop
  | .rat _, _ => True
  | .pi, _ => True
  | .var _, _ => True
  | .add a b, x => a.Guard x ∧ b.Guard x
  | .neg a, x => a.Guard x
  | .mul a b, x => a.Guard x ∧ b.Guard x
  | .inv a, x => a.Guard x ∧ 0 < a.eval x
  | .sqrt a, x => a.Guard x ∧ 0 < a.eval x
  | .sin a, x => a.Guard x
  | .cos a, x => a.Guard x

noncomputable def Expr.derivative {n : ℕ} : Expr n → Vec n → Vec n →L[ℝ] ℝ
  | .rat _, _ => 0
  | .pi, _ => 0
  | .var i, _ => ContinuousLinearMap.proj i
  | .add a b, x => a.derivative x + b.derivative x
  | .neg a, x => -a.derivative x
  | .mul a b, x => a.eval x • b.derivative x + b.eval x • a.derivative x
  | .inv a, x => -((a.eval x)^2)⁻¹ • a.derivative x
  | .sqrt a, x => (1 / (2 * Real.sqrt (a.eval x))) • a.derivative x
  | .sin a, x => Real.cos (a.eval x) • a.derivative x
  | .cos a, x => -Real.sin (a.eval x) • a.derivative x

theorem Expr.hasFDerivAt {n : ℕ} (e : Expr n) (x : Vec n) (h : e.Guard x) :
    HasFDerivAt e.eval (e.derivative x) x := by
  induction e with
  | rat q => exact hasFDerivAt_const _ _
  | pi => exact hasFDerivAt_const _ _
  | var i => exact hasFDerivAt_apply i x
  | add a b ha hb => exact (ha h.1).add (hb h.2)
  | neg a ha => exact (ha h).neg
  | mul a b ha hb => exact (ha h.1).mul (hb h.2)
  | inv a ha =>
    exact (hasDerivAt_inv (ne_of_gt h.2)).comp_hasFDerivAt x (ha h.1)
  | sqrt a ha => exact (ha h.1).sqrt (ne_of_gt h.2)
  | sin a ha => exact (ha h).sin
  | cos a ha => exact (ha h).cos

def Expr.isZero {n : ℕ} : Expr n → Bool
  | .rat q => q == 0
  | _ => false

def Expr.isOne {n : ℕ} : Expr n → Bool
  | .rat q => q == 1
  | _ => false

def Expr.smartAdd {n : ℕ} (a b : Expr n) : Expr n :=
  if a.isZero then b else if b.isZero then a else .add a b

def Expr.smartNeg {n : ℕ} (a : Expr n) : Expr n :=
  if a.isZero then .rat 0 else .neg a

def Expr.smartMul {n : ℕ} (a b : Expr n) : Expr n :=
  if a.isZero || b.isZero then .rat 0
  else if a.isOne then b else if b.isOne then a else .mul a b

theorem Expr.eval_zero_of_isZero {n : ℕ} (a : Expr n) (x : Vec n)
    (h : a.isZero = true) : a.eval x = 0 := by
  cases a <;> simp_all [isZero, eval]

theorem Expr.eval_one_of_isOne {n : ℕ} (a : Expr n) (x : Vec n)
    (h : a.isOne = true) : a.eval x = 1 := by
  cases a <;> simp_all [isOne, eval]

@[simp] theorem Expr.smartAdd_eval {n : ℕ} (a b : Expr n) (x : Vec n) :
    (a.smartAdd b).eval x = a.eval x + b.eval x := by
  unfold smartAdd
  split_ifs with ha hb
  · simp [eval_zero_of_isZero a x ha]
  · simp [eval_zero_of_isZero b x hb]
  · rfl

@[simp] theorem Expr.smartNeg_eval {n : ℕ} (a : Expr n) (x : Vec n) :
    a.smartNeg.eval x = -a.eval x := by
  unfold smartNeg
  split_ifs with ha
  · simp [eval, eval_zero_of_isZero a x ha]
  · rfl

@[simp] theorem Expr.smartMul_eval {n : ℕ} (a b : Expr n) (x : Vec n) :
    (a.smartMul b).eval x = a.eval x * b.eval x := by
  unfold smartMul
  split_ifs with hz ha hb
  · have hz' : a.isZero = true ∨ b.isZero = true := by simpa using hz
    rcases hz' with h | h
    · simp [eval, eval_zero_of_isZero a x h]
    · simp [eval, eval_zero_of_isZero b x h]
  · simp [eval_one_of_isOne a x ha]
  · simp [eval_one_of_isOne b x hb]
  · rfl

/-- Symbolic partial derivative, eliminating provably zero factors to keep
certificates sparse. Differentiating again supplies Hessian entries. -/
def Expr.diff {n : ℕ} (j : Fin n) : Expr n → Expr n
  | .rat _ => .rat 0
  | .pi => .rat 0
  | .var i => .rat (if i = j then 1 else 0)
  | .add a b => .smartAdd (a.diff j) (b.diff j)
  | .neg a => .smartNeg (a.diff j)
  | .mul a b => .smartAdd (.smartMul a (b.diff j)) (.smartMul b (a.diff j))
  | .inv a => .smartMul (.neg (.inv (.mul a a))) (a.diff j)
  | .sqrt a => .smartMul (.inv (.mul (.rat 2) (.sqrt a))) (a.diff j)
  | .sin a => .smartMul (.cos a) (a.diff j)
  | .cos a => .smartMul (.neg (.sin a)) (a.diff j)

theorem Expr.diff_eval {n : ℕ} (e : Expr n) (x : Vec n) (j : Fin n) :
    (e.diff j).eval x = e.derivative x (Pi.single j 1) := by
  induction e with
  | rat q => simp [diff, eval, derivative]
  | pi => simp [diff, eval, derivative]
  | var i =>
    simp only [diff, eval, derivative, ContinuousLinearMap.proj_apply]
    by_cases h : i = j
    · subst i; simp
    · simp [h]
  | add a b ha hb => simp [diff, eval, derivative, ha, hb]
  | neg a ha => simp [diff, eval, derivative, ha]
  | mul a b ha hb => simp [diff, eval, derivative, ha, hb]
  | inv a ha => simp [diff, eval, derivative, ha, pow_two]
  | sqrt a ha => simp [diff, eval, derivative, ha, one_div]
  | sin a ha => simp [diff, eval, derivative, ha]
  | cos a ha => simp [diff, eval, derivative, ha]

theorem Expr.derivative_apply {n : ℕ} (e : Expr n) (x v : Vec n) :
    e.derivative x v = ∑ j, (e.diff j).eval x * v j := by
  have hv : v = ∑ j, v j • Pi.single j (1 : ℝ) := by
    exact pi_eq_sum_univ' v
  conv_lhs => rw [hv]
  simp only [map_sum, map_smul, smul_eq_mul, ← e.diff_eval x]
  apply Finset.sum_congr rfl
  intro j _
  ring

/-- A checked partial derivative enclosure yields a row bound for the exact
Fréchet derivative, ready for the mean-value bridge. -/
theorem Expr.derivative_bound {n : ℕ} (e : Expr n) (x : Vec n) (b : Vec n)
    (h : ∀ j, |(e.diff j).eval x| ≤ b j) (v : Vec n) :
    |e.derivative x v| ≤ ∑ j, b j * |v j| := by
  rw [e.derivative_apply]
  apply (Finset.abs_sum_le_sum_abs _ _).trans
  apply Finset.sum_le_sum
  intro j _
  rw [abs_mul]
  exact mul_le_mul_of_nonneg_right (h j) (abs_nonneg _)

end Risley.OpticalExpr
