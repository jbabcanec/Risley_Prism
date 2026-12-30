import Mathlib.Data.Matrix.Mul
import Mathlib.Algebra.Order.Group.MinMax
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.GCongr
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Positivity

/-!
# Uniform projected recovery with bounded measurement and arithmetic errors

Dimension-independent finite-iteration logic. Optical enclosures are explicit
hypotheses, not axioms and not inferred from a successful numerical fit.
-/

namespace Risley.UniformRecovery

open scoped BigOperators

abbrev Vec (n : ℕ) := Fin n → ℝ

def InBox {n : ℕ} (lo hi x : Vec n) : Prop :=
  ∀ i, lo i ≤ x i ∧ x i ≤ hi i

def clip (lo hi x : ℝ) : ℝ := max lo (min hi x)

def project {n : ℕ} (lo hi x : Vec n) : Vec n :=
  fun i => clip (lo i) (hi i) (x i)

theorem clip_mem (lo hi x : ℝ) (h : lo ≤ hi) :
    lo ≤ clip lo hi x ∧ clip lo hi x ≤ hi := by
  exact ⟨le_max_left _ _, max_le h (min_le_left _ _)⟩

theorem clip_self (lo hi x : ℝ) (hlo : lo ≤ x) (hhi : x ≤ hi) :
    clip lo hi x = x := by simp [clip, min_eq_right hhi, max_eq_right hlo]

theorem clip_nonexpansive (lo hi x y : ℝ) :
    |clip lo hi x - clip lo hi y| ≤ |x-y| := by
  have h₁ := abs_max_sub_max_le_max lo (min hi x) lo (min hi y)
  have h₂ := abs_min_sub_min_le_max hi x hi y
  simp only [sub_self, abs_zero] at h₁ h₂
  rw [max_eq_right (abs_nonneg (min hi x - min hi y))] at h₁
  rw [max_eq_right (abs_nonneg (x-y))] at h₂
  exact h₁.trans h₂

def correction {n m : ℕ} (F : Vec n → Vec m)
    (C : Matrix (Fin n) (Fin m) ℝ) (x : Vec n) : Vec n :=
  x - C.mulVec (F x)

def step {n m : ℕ} (lo hi : Vec n) (F : Vec n → Vec m)
    (C : Matrix (Fin n) (Fin m) ℝ) (y : Vec m) (x : Vec n) : Vec n :=
  project lo hi (correction F C x + C.mulVec y)

theorem step_mem {n m : ℕ} (lo hi : Vec n) (F : Vec n → Vec m)
    (C : Matrix (Fin n) (Fin m) ℝ) (y : Vec m) (x : Vec n)
    (hbox : ∀ i, lo i ≤ hi i) : InBox lo hi (step lo hi F C y x) := by
  intro i
  exact clip_mem _ _ _ (hbox i)

theorem mulVec_abs_bound {n m : ℕ} (C : Matrix (Fin n) (Fin m) ℝ)
    (v : Vec m) (η : ℝ) (hv : ∀ j, |v j| ≤ η) (i : Fin n) :
    |C.mulVec v i| ≤ (∑ j, |C i j|) * η := by
  calc
    |C.mulVec v i| ≤ ∑ j, |C i j * v j| := by
      simpa only [Matrix.mulVec, dotProduct] using
        Finset.abs_sum_le_sum_abs (fun j : Fin m => C i j * v j) Finset.univ
    _ ≤ ∑ j, |C i j| * η := by
      apply Finset.sum_le_sum
      intro j _
      rw [abs_mul]
      exact mul_le_mul_of_nonneg_left (hv j) (abs_nonneg _)
    _ = _ := by rw [Finset.sum_mul]

/-- One exact projected step, valid for every compatible truth in the box. -/
theorem step_error {n m : ℕ} (lo hi : Vec n) (F : Vec n → Vec m)
    (C : Matrix (Fin n) (Fin m) ℝ) (B : Matrix (Fin n) (Fin n) ℝ)
    (y : Vec m) (x θ : Vec n) (η : ℝ)
    (hθ : InBox lo hi θ)
    (hnoise : ∀ j, |y j - F θ j| ≤ η)
    (hslope : ∀ i, |correction F C x i - correction F C θ i| ≤
      ∑ j, B i j * |x j - θ j|) :
    ∀ i, |step lo hi F C y x i - θ i| ≤
      (∑ j, B i j * |x j - θ j|) + (∑ j, |C i j|) * η := by
  intro i
  have hn := mulVec_abs_bound C (y - F θ) η hnoise i
  have hid : (correction F C x + C.mulVec y) i - θ i =
      (correction F C x i - correction F C θ i) + C.mulVec (y - F θ) i := by
    simp only [correction, Pi.sub_apply, Pi.add_apply, Matrix.mulVec_sub]
    ring
  calc
    |step lo hi F C y x i - θ i| =
        |clip (lo i) (hi i) ((correction F C x + C.mulVec y) i) -
          clip (lo i) (hi i) (θ i)| := by
      rw [clip_self _ _ _ (hθ i).1 (hθ i).2]
      rfl
    _ ≤ |(correction F C x + C.mulVec y) i - θ i| := clip_nonexpansive _ _ _ _
    _ ≤ _ := by rw [hid]; exact (abs_add_le _ _).trans (add_le_add (hslope i) hn)

/-- A verified error table certifies every computed step, including rounding. -/
theorem finite_error_table {n : ℕ} (B : Matrix (Fin n) (Fin n) ℝ)
    (hB : ∀ i j, 0 ≤ B i j) (x : ℕ → Vec n) (θ ν : Vec n)
    (q e : ℕ → Vec n)
    (hstart : ∀ i, |x 0 i - θ i| ≤ e 0 i)
    (hstep : ∀ k i, |x (k + 1) i - θ i| ≤
      (∑ j, B i j * |x k j - θ j|) + ν i + q k i)
    (htable : ∀ k i, (∑ j, B i j * e k j) + ν i + q k i ≤ e (k + 1) i) :
    ∀ k i, |x k i - θ i| ≤ e k i := by
  intro k
  induction k with
  | zero => exact hstart
  | succ k ih =>
    intro i
    apply (hstep k i).trans
    apply le_trans _ (htable k i)
    exact add_le_add (add_le_add
      (Finset.sum_le_sum fun j _ => mul_le_mul_of_nonneg_left (ih j) (hB i j))
      le_rfl) le_rfl

/-- Uniform geometric envelope: measurement and rounding budgets enter together. -/
theorem weighted_geometric_bound {n : ℕ}
    (B : Matrix (Fin n) (Fin n) ℝ) (w : Vec n)
    (hB : ∀ i j, 0 ≤ B i j) (hw : ∀ i, 0 ≤ w i)
    (β R a : ℝ) (hβ : 0 ≤ β) (hR : 0 ≤ R) (ha : 0 ≤ a)
    (hrow : ∀ i, (∑ j, B i j * w j) ≤ β * w i)
    (x : ℕ → Vec n) (θ : Vec n)
    (hstart : ∀ i, |x 0 i - θ i| ≤ w i * R)
    (hstep : ∀ k i, |x (k + 1) i - θ i| ≤
      (∑ j, B i j * |x k j - θ j|) + (1 - β) * w i * a) :
    ∀ k i, |x k i - θ i| ≤ w i * (β^k * R + a) := by
  intro k
  induction k with
  | zero =>
    intro i
    simp only [pow_zero, one_mul]
    exact (hstart i).trans (by nlinarith [hw i])
  | succ k ih =>
    intro i
    have hs : 0 ≤ β^k * R + a := by positivity
    have hsum : (∑ j, B i j * |x k j - θ j|) ≤
        (∑ j, B i j * w j) * (β^k * R + a) := by
      rw [Finset.sum_mul]
      apply Finset.sum_le_sum
      intro j _
      calc
        B i j * |x k j - θ j| ≤ B i j * (w j * (β^k * R + a)) :=
          mul_le_mul_of_nonneg_left (ih j) (hB i j)
        _ = _ := by ring
    have hrow' := mul_le_mul_of_nonneg_right (hrow i) hs
    have he := (hstep k i).trans (add_le_add (hsum.trans hrow') le_rfl)
    calc
      |x (k+1) i - θ i| ≤ β * w i * (β^k * R + a) + (1-β)*w i*a := he
      _ = w i * (β^(k+1) * R + a) := by rw [pow_succ]; ring

/-- A finite, checkable stopping criterion, in all coordinates simultaneously. -/
theorem finite_accuracy {n : ℕ} (x : ℕ → Vec n) (θ w ε : Vec n)
    (β R a : ℝ) (N : ℕ)
    (henvelope : ∀ k i, |x k i - θ i| ≤ w i * (β ^ k * R + a))
    (hbudget : ∀ i, w i * (β ^ N * R + a) ≤ ε i) :
    ∀ i, |x N i - θ i| ≤ ε i :=
  fun i => (henvelope N i).trans (hbudget i)

/-- Add a verified bound on the discrepancy of an implemented step. -/
theorem computed_step_error {n m : ℕ} (lo hi : Vec n) (F : Vec n → Vec m)
    (C : Matrix (Fin n) (Fin m) ℝ) (B : Matrix (Fin n) (Fin n) ℝ)
    (y : Vec m) (x θ next q : Vec n) (η : ℝ)
    (hθ : InBox lo hi θ) (hnoise : ∀ j, |y j - F θ j| ≤ η)
    (hslope : ∀ i, |correction F C x i - correction F C θ i| ≤
      ∑ j, B i j * |x j - θ j|)
    (hround : ∀ i, |next i - step lo hi F C y x i| ≤ q i) :
    ∀ i, |next i - θ i| ≤
      (∑ j, B i j * |x j - θ j|) + (∑ j, |C i j|) * η + q i := by
  intro i
  have ht := step_error lo hi F C B y x θ η hθ hnoise hslope i
  have he := abs_sub_le (next i) (step lo hi F C y x i) (θ i)
  linarith [hround i]

/-- Finite certificate tables need only check rows before the stopping index. -/
theorem finite_error_table_upto {n : ℕ} (N : ℕ)
    (B : Matrix (Fin n) (Fin n) ℝ) (hB : ∀ i j, 0 ≤ B i j)
    (x : ℕ → Vec n) (θ ν : Vec n) (e : ℕ → Vec n)
    (hstart : ∀ i, |x 0 i - θ i| ≤ e 0 i)
    (hstep : ∀ k < N, ∀ i, |x (k + 1) i - θ i| ≤
      (∑ j, B i j * |x k j - θ j|) + ν i)
    (htable : ∀ k < N, ∀ i, (∑ j, B i j * e k j) + ν i ≤ e (k + 1) i) :
    ∀ k ≤ N, ∀ i, |x k i - θ i| ≤ e k i := by
  intro k
  induction k with
  | zero => intro _; exact hstart
  | succ k ih =>
    intro hk i
    have hk' : k < N := Nat.lt_of_succ_le hk
    have prev := ih (Nat.le_of_lt hk')
    apply (hstep k hk' i).trans
    apply le_trans _ (htable k hk' i)
    exact add_le_add
      (Finset.sum_le_sum fun j _ => mul_le_mul_of_nonneg_left (prev j) (hB i j)) le_rfl

end Risley.UniformRecovery
