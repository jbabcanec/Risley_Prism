import ArbitraryNine
import CountableTimes

/-! Countable exceptions on the whole real line for the comparison
prior with unrestricted rates. -/
noncomputable section
namespace Wedge.Arbitrary
open Set Wedge.AnalyticOptics Wedge.AnalyticOptics.Record
open Wedge.Fold Wedge.Specialization Wedge.Tenth Wedge.GlobalReduction Wedge.Flow
set_option maxHeartbeats 2000000

def TenIdentifies (τ : Fin 9 → ℝ) : Prop :=
  ∃ T : Set ℝ, T.Countable ∧ ∀ t ∉ T,
    ∃ E : Set Parameters, IsMeagre E ∧
      ∀ x ∈ unrestricted, x ∉ E → x ∈ domain τ → valid x t →
      ∀ y ∈ unrestricted, y ∈ domain τ → valid y t →
      trace τ x = trace τ y → posn x t = posn y t → x = y

theorem unbounded {τ : Fin 9 → ℝ} (proof17 : GenericIdentification) (w : RankWitness τ) :
    TenIdentifies τ := by
  refine ⟨_,fewTimes proof17 τ (countable_rivals w (fun _ h => h.2.1)),?_⟩
  intro t ht
  rw [failures_eq locally_unrestricted] at ht
  have small : IsMeagre (exceptions unrestricted τ t) :=
    Classical.byContradiction ht
  refine ⟨_,small,?_⟩
  intro x hx ok dx vx y hy dy vy e v
  by_contra ne
  exact ok ⟨y,⟨hx,hy,ne,dx,dy,e⟩,vx,vy,v⟩

theorem unbounded_of_multiple {τ : Fin 9 → ℝ} (proof17 : GenericIdentification)
    {P : Set Parameters} (idx : ∀ x ∈ P, indicesAtLeastOne x)
    (h : Multiple τ P) : TenIdentifies τ :=
  unbounded proof17 (rank_of_multiple idx h)

#print axioms unbounded
#print axioms unbounded_of_multiple
end Wedge.Arbitrary
