import Risley.DerivativeBridge
import Mathlib.Analysis.Calculus.FDeriv.Linear

namespace Risley.UniformRecovery
open scoped BigOperators

noncomputable def rowMap {n : ℕ} (a : Vec n) : Vec n →L[ℝ] ℝ :=
  ∑ j, a j • ContinuousLinearMap.proj j

@[simp] theorem rowMap_apply {n : ℕ} (a v : Vec n) :
    rowMap a v = ∑ j, a j * v j := by simp [rowMap]

/-- Mean-value bound for the remainder after subtracting an arbitrary fixed
linear reference. Applied to a Jacobian entry, this retains Hessian cancellation. -/
theorem affine_remainder {n : ℕ} (S : Set (Vec n)) (hS : Convex ℝ S)
    (f : Vec n → ℝ) (D : Vec n → Vec n →L[ℝ] ℝ) (a b : Vec n)
    (hd : ∀ z ∈ S, HasFDerivWithinAt f (D z) S z)
    (hb : ∀ z ∈ S, ∀ v, |D z v - ∑ j, a j * v j| ≤ ∑ j, b j * |v j|)
    (x c : Vec n) (hx : x ∈ S) (hc : c ∈ S) :
    |f x - f c - ∑ j, a j * (x j-c j)| ≤ ∑ j, b j * |x j-c j| := by
  have hh : ∀ z ∈ S, HasFDerivWithinAt (fun y => f y-rowMap a y)
      (D z-rowMap a) S z := by
    intro z hz
    exact (hd z hz).sub (rowMap a).hasFDerivAt.hasFDerivWithinAt
  have ht := row_mean_value S hS (fun y => f y-rowMap a y)
    (fun z => D z-rowMap a) b hh
    (fun z hz v => by simpa only [ContinuousLinearMap.sub_apply, rowMap_apply] using hb z hz v)
    c x hc hx
  have he : (f x-rowMap a x)-(f c-rowMap a c) =
      f x-f c-∑ j, a j*(x j-c j) := by
    simp only [rowMap_apply, mul_sub, Finset.sum_sub_distrib]
    ring
  rwa [he] at ht

theorem abs_sum_mul_le {n : ℕ} (a v r : Vec n) (h : ∀ j, |v j| ≤ r j) :
    |∑ j, a j*v j| ≤ ∑ j, |a j| * r j := by
  apply (Finset.abs_sum_le_sum_abs _ _).trans
  apply Finset.sum_le_sum
  intro j _
  rw [abs_mul]
  exact mul_le_mul_of_nonneg_left (h j) (abs_nonneg _)

/-- The cancellation-preserving second-order preconditioner inequality, one
matrix entry at a time. All coefficient references may be arbitrary exact reals. -/
theorem preconditioned_second_order {n m : ℕ} (C J J₀ ρ R : Vec m)
    (H : Matrix (Fin m) (Fin n) ℝ) (δ r : Vec n) (identity E₀ : ℝ)
    (hdecomp : ∀ i, J i = J₀ i + (∑ l, H i l * δ l) + ρ i)
    (hδ : ∀ l, |δ l| ≤ r l) (hρ : ∀ i, |ρ i| ≤ R i)
    (hE : |identity - ∑ i, C i * J₀ i| ≤ E₀) :
    |identity - ∑ i, C i * J i| ≤ E₀ +
      (∑ l, |∑ i, C i * H i l| * r l) + (∑ i, |C i| * R i) := by
  have hj : (∑ i, C i*J i) = (∑ i, C i*J₀ i) +
      (∑ l, (∑ i, C i*H i l)*δ l) + (∑ i, C i*ρ i) := by
    simp_rw [hdecomp, mul_add, Finset.sum_add_distrib, Finset.mul_sum]
    congr 1
    congr 1
    rw [Finset.sum_comm]
    apply Finset.sum_congr rfl
    intro l _
    rw [Finset.sum_mul]
    apply Finset.sum_congr rfl
    intro i _
    ring
  have hlinear := abs_sum_mul_le (fun l => ∑ i, C i*H i l) δ r hδ
  have hrem := abs_sum_mul_le C ρ R hρ
  rw [hj]
  have h₁ := abs_sub (identity - ∑ i, C i*J₀ i)
    (∑ l, (∑ i, C i*H i l)*δ l)
  have h₂ := abs_sub ((identity - ∑ i, C i*J₀ i) -
    ∑ l, (∑ i, C i*H i l)*δ l) (∑ i, C i*ρ i)
  have he : identity - ((∑ i, C i*J₀ i) +
      (∑ l, (∑ i, C i*H i l)*δ l) + (∑ i, C i*ρ i)) =
      ((identity - ∑ i, C i*J₀ i) - ∑ l, (∑ i, C i*H i l)*δ l) - ∑ i, C i*ρ i := by ring
  rw [he]
  linarith

end Risley.UniformRecovery
