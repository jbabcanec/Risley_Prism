import FactorDivide
import FactorLine

noncomputable section
open Filter Topology Set
namespace Wedge.Factor
set_option maxHeartbeats 1800000
variable {E : Type} [NormedAddCommGroup E] [NormedSpace ℝ E]

/-- Clear exactly the time factors of an analytic germ. The zero locus
away from the distinguished time is unchanged, and a nonzero restriction
to its time slice remains. -/
theorem remove_time {f : E × ℝ → ℝ} {x : E} {t : ℝ}
    (a : AnalyticAt ℝ f (x,t)) (h : ¬ ∀ᶠ z in 𝓝 (x,t), f z = 0) :
    ∃ g : E × ℝ → ℝ, AnalyticAt ℝ g (x,t) ∧
      (¬ ∀ᶠ y in 𝓝 x, g (y,t) = 0) ∧
      ∀ᶠ z in 𝓝 (x,t), z.2 ≠ t → (f z = 0 ↔ g z = 0) := by
  by_contra fail
  apply no_infinite_divisibility a h
  intro n
  induction n with
  | zero => exact ⟨f,a,Eventually.of_forall fun _ => by simp⟩
  | succ n ih =>
    obtain ⟨g,ag,fac⟩ := ih
    have slice : ∀ᶠ y in 𝓝 x, g (y,t) = 0 := by
      by_contra nz
      apply fail
      refine ⟨g,ag,nz,?_⟩
      filter_upwards [fac] with z eq
      intro ne
      rw [eq,mul_eq_zero,or_iff_right (pow_ne_zero n (sub_ne_zero.mpr ne))]
    obtain ⟨k,ak,d⟩ := split_time ag slice
    refine ⟨k,ak,?_⟩
    filter_upwards [fac,d] with z hz hd
    rw [hz,hd,pow_succ,mul_assoc]

#print axioms remove_time
end Wedge.Factor
