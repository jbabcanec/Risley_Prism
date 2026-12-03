import Risley.OpticalEnclosure
import Risley.SecondOrderBridge
import Risley.RationalBudget
import Mathlib.Analysis.Convex.SpecificFunctions.Basic

/-! A finite, proof-carrying optical recovery certificate. Analytic premises
are discharged by optical-expression enclosure proofs; rational inequalities
are finite checks. This module does not assert that an arbitrary certificate
or a particular generated numerical instance passes those checks. -/
namespace Risley.OpticalRecovery
open Risley.OpticalExpr Risley.OpticalEnclosure Risley.RationalEnclosure
open Risley.UniformRecovery
open scoped BigOperators

def Domain {n : ℕ} (box : Fin n → Ball) : Set (Vec n) :=
  {x | ∀ i, (box i).Mem (x i)}

def lower {n : ℕ} (box : Fin n → Ball) : Vec n :=
  fun i => (box i).mid - (box i).rad
def upper {n : ℕ} (box : Fin n → Ball) : Vec n :=
  fun i => (box i).mid + (box i).rad
def center {n : ℕ} (box : Fin n → Ball) : Vec n := fun i => (box i).mid
def pointBox {n : ℕ} (box : Fin n → Ball) : Fin n → Ball :=
  fun i => ⟨(box i).mid, 0⟩

theorem domain_iff {n : ℕ} (box : Fin n → Ball) (x : Vec n) :
    x ∈ Domain box ↔ InBox (lower box) (upper box) x := by
  simp only [Domain, Set.mem_setOf_eq, InBox, lower, upper, Ball.Mem, abs_le]
  constructor <;> intro h i <;> constructor <;> have := h i <;> linarith

theorem domain_convex {n : ℕ} (box : Fin n → Ball) : Convex ℝ (Domain box) := by
  have he : Domain box = Set.Icc (lower box) (upper box) := by
    ext x
    rw [domain_iff]
    simp only [Set.mem_Icc, Pi.le_def, InBox]
    exact forall_and
  rw [he]
  exact convex_Icc _ _

theorem center_mem {n : ℕ} (box : Fin n → Ball) (hr : ∀ i, 0 ≤ (box i).rad) :
    center box ∈ Domain box := by
  intro i
  simp only [Ball.Mem, center, sub_self, abs_zero]
  exact_mod_cast hr i

theorem center_point_mem {n : ℕ} (box : Fin n → Ball) :
    center box ∈ Domain (pointBox box) := by
  intro i
  simp [Ball.Mem, center, pointBox]

theorem hessian_remainder {n : ℕ} (box : Fin n → Ball) (hr : ∀ i, 0 ≤ (box i).rad)
    (e : Expr n) (j : Fin n) (g : Ball) (H : Fin n → Ball)
    (hg : Certified box (e.diff j) g)
    (hH : ∀ k, Certified box ((e.diff j).diff k) (H k))
    (x : Vec n) (hx : x ∈ Domain box) :
    |(e.diff j).eval x - (e.diff j).eval (center box) -
      ∑ k, ((H k).mid : ℝ) * (x k - center box k)| ≤
      ∑ k, ((H k).rad : ℝ) * ((box k).rad : ℝ) := by
  have hd : ∀ z ∈ Domain box, HasFDerivWithinAt (e.diff j).eval
      ((e.diff j).derivative z) (Domain box) z := by
    intro z hz
    exact (hg.hasFDerivAt z hz).hasFDerivWithinAt
  have hb : ∀ z ∈ Domain box, ∀ v,
      |(e.diff j).derivative z v - ∑ k, ((H k).mid : ℝ) * v k| ≤
        ∑ k, ((H k).rad : ℝ) * |v k| := by
    intro z hz v
    rw [Expr.derivative_apply, ← Finset.sum_sub_distrib]
    have he : (∑ k, (((e.diff j).diff k).eval z * v k - (H k).mid * v k)) =
        ∑ k, (((e.diff j).diff k).eval z - (H k).mid) * v k := by
      apply Finset.sum_congr rfl
      intro k _
      ring
    rw [he]
    apply (Finset.abs_sum_le_sum_abs _ _).trans
    apply Finset.sum_le_sum
    intro k _
    rw [abs_mul]
    exact mul_le_mul_of_nonneg_right ((hH k).sound z hz).2 (abs_nonneg _)
  have ht := affine_remainder (Domain box) (domain_convex box) (e.diff j).eval
    (e.diff j).derivative (fun k => (H k).mid) (fun k => (H k).rad) hd hb
    x (center box) hx (center_mem box hr)
  apply ht.trans
  apply Finset.sum_le_sum
  intro k _
  have hh := ((hH k).sound x hx).2
  have hp : (0 : ℝ) ≤ (H k).rad := (abs_nonneg _).trans hh
  exact mul_le_mul_of_nonneg_left (hx k) hp

noncomputable def forward {n m : ℕ} (e : Fin m → Expr n) (x : Vec n) : Vec m :=
  fun i => (e i).eval x

noncomputable def correctionDerivative {n m : ℕ} (e : Fin m → Expr n)
    (C : Matrix (Fin n) (Fin m) ℝ) (x : Vec n) (i : Fin n) : Vec n →L[ℝ] ℝ :=
  ContinuousLinearMap.proj i - ∑ a, C i a • (e a).derivative x

theorem correction_hasFDerivAt {n m : ℕ} (box : Fin n → Ball)
    (e : Fin m → Expr n) (values : Fin m → Ball)
    (cert : ∀ a, Certified box (e a) (values a))
    (C : Matrix (Fin n) (Fin m) ℝ) (x : Vec n) (hx : x ∈ Domain box) (i : Fin n) :
    HasFDerivAt (fun z => correction (forward e) C z i)
      (correctionDerivative e C x i) x := by
  have hs := HasFDerivAt.fun_sum (u := Finset.univ)
    (fun a _ => ((cert a).hasFDerivAt x hx).const_smul (C i a))
  simpa only [correctionDerivative, correction, forward, Pi.sub_apply,
    Matrix.mulVec, dotProduct, Pi.smul_apply, smul_eq_mul] using
    (hasFDerivAt_apply i x).fun_sub hs

theorem correction_derivative_bound {n m : ℕ} (e : Fin m → Expr n)
    (C : Matrix (Fin n) (Fin m) ℝ) (B : Matrix (Fin n) (Fin n) ℝ)
    (x : Vec n) (h : ∀ i j, |(if i = j then 1 else 0) -
      ∑ a, C i a * ((e a).diff j).eval x| ≤ B i j) (i : Fin n) (v : Vec n) :
    |correctionDerivative e C x i v| ≤ ∑ j, B i j * |v j| := by
  have he : correctionDerivative e C x i v =
      ∑ j, ((if i = j then 1 else 0) - ∑ a, C i a * ((e a).diff j).eval x) * v j := by
    simp only [correctionDerivative, sub_apply, ContinuousLinearMap.proj_apply,
      ContinuousLinearMap.sum_apply, ContinuousLinearMap.smul_apply,
      smul_eq_mul, Expr.derivative_apply, sub_mul, Finset.sum_sub_distrib]
    simp only [ite_mul, one_mul, zero_mul, Finset.sum_ite_eq, Finset.mem_univ, if_true]
    congr 1
    simp_rw [Finset.mul_sum, Finset.sum_mul, mul_assoc]
    exact Finset.sum_comm
  rw [he]
  apply (Finset.abs_sum_le_sum_abs _ _).trans
  apply Finset.sum_le_sum
  intro j _
  rw [abs_mul]
  exact mul_le_mul_of_nonneg_right (h i j) (abs_nonneg _)

theorem optical_secant {n m : ℕ} (box : Fin n → Ball)
    (e : Fin m → Expr n) (values : Fin m → Ball)
    (cert : ∀ a, Certified box (e a) (values a))
    (C : Matrix (Fin n) (Fin m) ℝ) (B : Matrix (Fin n) (Fin n) ℝ)
    (h : ∀ z ∈ Domain box, ∀ i j, |(if i = j then 1 else 0) -
      ∑ a, C i a * ((e a).diff j).eval z| ≤ B i j)
    (x y : Vec n) (hx : x ∈ Domain box) (hy : y ∈ Domain box) :
    ∀ i, |correction (forward e) C x i - correction (forward e) C y i| ≤
      ∑ j, B i j * |x j - y j| := by
  intro i
  exact row_mean_value (Domain box) (domain_convex box) _
    (fun z => correctionDerivative e C z i) (B i)
    (fun z hz => (correction_hasFDerivAt box e values cert C z hz i).hasFDerivWithinAt)
    (fun z hz v => correction_derivative_bound e C B z (h z hz) i v) y x hy hx

theorem center_defect {n m : ℕ} (box : Fin n → Ball)
    (e : Fin m → Expr n) (J : Fin m → Fin n → Ball)
    (cert : ∀ a j, Certified (pointBox box) ((e a).diff j) (J a j))
    (C : Matrix (Fin n) (Fin m) ℝ) (i j : Fin n) :
    |(if i = j then 1 else 0) - ∑ a, C i a * ((e a).diff j).eval (center box)| ≤
      |(if i = j then 1 else 0) - ∑ a, C i a * ((J a j).mid : ℝ)| +
      ∑ a, |C i a| * ((J a j).rad : ℝ) := by
  have h := abs_sum_mul_le (C i)
    (fun a => ((e a).diff j).eval (center box) - (J a j).mid)
    (fun a => (J a j).rad)
    (fun a => ((cert a j).sound (center box) (center_point_mem box)).2)
  have he : (if i = j then (1 : ℝ) else 0) -
      (∑ a, C i a * ((e a).diff j).eval (center box)) =
      ((if i = j then 1 else 0) - ∑ a, C i a * ((J a j).mid : ℝ)) -
      (∑ a, C i a * (((e a).diff j).eval (center box) - (J a j).mid)) := by
    simp only [mul_sub, Finset.sum_sub_distrib]
    ring
  rw [he]
  exact (abs_sub _ _).trans (add_le_add le_rfl h)

/-- Entirely rational sufficient bound for one entry of I-C DF on the box. -/
def slopeBound {n m : ℕ} (box : Fin n → Ball)
    (C : Matrix (Fin n) (Fin m) ℚ) (J : Fin m → Fin n → Ball)
    (H : Fin m → Fin n → Fin n → Ball) (i j : Fin n) : ℚ :=
  |(if i = j then 1 else 0) - ∑ a, C i a * (J a j).mid| +
    (∑ a, |C i a| * (J a j).rad) +
    (∑ k, |∑ a, C i a * (H a j k).mid| * (box k).rad) +
    (∑ a, |C i a| * ∑ k, (H a j k).rad * (box k).rad)

theorem optical_matrix_bound {n m : ℕ} (box : Fin n → Ball)
    (hr : ∀ i, 0 ≤ (box i).rad) (e : Fin m → Expr n)
    (G J : Fin m → Fin n → Ball) (H : Fin m → Fin n → Fin n → Ball)
    (cg : ∀ a j, Certified box ((e a).diff j) (G a j))
    (cj : ∀ a j, Certified (pointBox box) ((e a).diff j) (J a j))
    (ch : ∀ a j k, Certified box (((e a).diff j).diff k) (H a j k))
    (C : Matrix (Fin n) (Fin m) ℚ) (x : Vec n) (hx : x ∈ Domain box) (i j : Fin n) :
    |(if i = j then 1 else 0) - ∑ a, (C i a : ℝ) * ((e a).diff j).eval x| ≤
      (slopeBound box C J H i j : ℝ) := by
  have h := preconditioned_second_order
    (fun a => (C i a : ℝ)) (fun a => ((e a).diff j).eval x)
    (fun a => ((e a).diff j).eval (center box))
    (fun a => ((e a).diff j).eval x - ((e a).diff j).eval (center box) -
      ∑ k, ((H a j k).mid : ℝ) * (x k - center box k))
    (fun a => ∑ k, ((H a j k).rad : ℝ) * ((box k).rad : ℝ))
    (fun a k => ((H a j k).mid : ℝ))
    (fun k => x k - center box k) (fun k => ((box k).rad : ℝ))
    (if i = j then 1 else 0)
    (|(if i = j then 1 else 0) - ∑ a, (C i a : ℝ) * ((J a j).mid : ℝ)| +
      ∑ a, |(C i a : ℝ)| * ((J a j).rad : ℝ))
    (fun _ => by ring) hx
    (fun a => hessian_remainder box hr (e a) j (G a j) (H a j) (cg a j) (ch a j) x hx)
    (center_defect box e J cj (fun i a => (C i a : ℝ)) i j)
  simpa only [slopeBound, Rat.cast_add, Rat.cast_sub, Rat.cast_abs,
    Rat.cast_sum, Rat.cast_mul, apply_ite, Rat.cast_one, Rat.cast_zero] using h

end Risley.OpticalRecovery
