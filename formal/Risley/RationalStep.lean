import Risley.CertifiedRecovery

/-! A checked rational implementation of a projected step. Elementary-function
approximations are accepted only with expression-enclosure proofs at the actual
iterate. No floating-point rounding assumption enters the step theorem. -/
namespace Risley.RationalStep
open Risley.UniformRecovery Risley.OpticalRecovery Risley.CertifiedRecovery
open Risley.OpticalExpr Risley.OpticalEnclosure Risley.RationalEnclosure
open scoped BigOperators

def point {n : ℕ} (x : Fin n → ℚ) : Fin n → Ball := fun i => ⟨x i,0⟩

def update {n m : ℕ} (box : Fin n → Ball) (C : Matrix (Fin n) (Fin m) ℚ)
    (values : Fin m → Ball) (x : Fin n → ℚ) (y : Fin m → ℚ) : Fin n → ℚ :=
  fun i => max ((box i).mid-(box i).rad) (min ((box i).mid+(box i).rad)
    (x i - ∑ a, C i a * ((values a).mid-y a)))

theorem update_error {n m : ℕ} (box : Fin n → Ball) (e : Fin m → Expr n)
    (C : Matrix (Fin n) (Fin m) ℚ) (values : Fin m → Ball)
    (x : Fin n → ℚ) (y : Fin m → ℚ)
    (cert : ∀ a, Certified (point x) (e a) (values a)) (i : Fin n) :
    |(update box C values x y i : ℝ) - step (lower box) (upper box) (forward e)
      (fun i a => (C i a : ℝ)) (fun a => (y a : ℝ)) (fun j => (x j : ℝ)) i| ≤
      ∑ a, |(C i a : ℝ)| * ((values a).rad : ℝ) := by
  have hx : ∀ j, (point x j).Mem (x j : ℝ) := by intro j; simp [point, Ball.Mem]
  have hv : ∀ a, |(e a).eval (fun j => (x j : ℝ)) - ((values a).mid : ℝ)| ≤
      ((values a).rad : ℝ) := fun a => ((cert a).sound _ hx).2
  have hb := abs_sum_mul_le (fun a => (C i a : ℝ))
    (fun a => (e a).eval (fun j => (x j : ℝ)) - ((values a).mid : ℝ))
    (fun a => ((values a).rad : ℝ)) hv
  have hu : (update box C values x y i : ℝ) =
      clip (lower box i) (upper box i)
        ((x i : ℝ) - ∑ a, (C i a : ℝ) * (((values a).mid : ℝ)-(y a : ℝ))) := by
    simp only [update, Rat.cast_max, Rat.cast_min, Rat.cast_sub, Rat.cast_add,
      Rat.cast_sum, Rat.cast_mul, clip, lower, upper]
  rw [hu]
  apply (clip_nonexpansive _ _ _ _).trans
  have he : ((x i : ℝ) - ∑ a, (C i a : ℝ) * (((values a).mid : ℝ)-(y a : ℝ))) -
      (correction (forward e) (fun i a => (C i a : ℝ)) (fun j => (x j : ℝ)) +
        Matrix.mulVec (fun i a => (C i a : ℝ)) (fun a => (y a : ℝ))) i =
      ∑ a, (C i a : ℝ) * ((e a).eval (fun j => (x j : ℝ)) - ((values a).mid : ℝ)) := by
    simp only [correction, forward, Pi.sub_apply, Pi.add_apply, Matrix.mulVec,
      dotProduct, mul_sub, Finset.sum_sub_distrib]
    ring
  rw [he]
  exact hb

structure Run {n m N : ℕ} (d : Data n m N) where
  observations : Fin m → ℚ
  points : Fin (N+1) → Fin n → ℚ
  values : Fin N → Fin m → Ball

structure Run.Valid {n m N : ℕ} {d : Data n m N} (r : Run d) : Prop where
  initial : ∀ i, r.points 0 i = (d.box i).mid
  membership : ∀ k i, |r.points k i - (d.box i).mid| ≤ (d.box i).rad
  optical : ∀ k a, Certified (point (r.points k.castSucc)) (d.expressions a) (r.values k a)
  equation : ∀ k, r.points k.succ = update d.box d.preconditioner (r.values k)
    (r.points k.castSucc) r.observations
  precision : ∀ k i, (∑ a, |d.preconditioner i a| * (r.values k a).rad) ≤ d.rounding i

/-- A successfully checked rational run inherits the universal optical accuracy
theorem. The only truth-dependent premises are hardware membership and noise. -/
theorem Run.Valid.recovery {n m N : ℕ} {d : Data n m N} {r : Run d}
    (hd : Risley.CertifiedRecovery.Valid d) (hr : r.Valid) (θ : Vec n)
    (htruth : θ ∈ Domain d.box)
    (hnoise : ∀ a, |(r.observations a : ℝ)-forward d.expressions θ a| ≤ (d.noise : ℝ)) :
    ∀ i, |(r.points (Fin.last N) i : ℝ)-θ i| ≤ (d.budget.target i : ℝ) := by
  apply hd.recovery (fun k i => (r.points k i : ℝ)) (fun a => (r.observations a : ℝ)) θ htruth hnoise
  · funext i
    dsimp [center]
    exact_mod_cast hr.initial i
  · intro k i
    change |(r.points k i : ℝ) - ((d.box i).mid : ℝ)| ≤ ((d.box i).rad : ℝ)
    exact_mod_cast hr.membership k i
  · intro k i
    rw [hr.equation k]
    apply (update_error d.box d.expressions d.preconditioner (r.values k)
      (r.points k.castSucc) r.observations (hr.optical k) i).trans
    exact_mod_cast hr.precision k i

#print axioms Run.Valid.recovery
end Risley.RationalStep
