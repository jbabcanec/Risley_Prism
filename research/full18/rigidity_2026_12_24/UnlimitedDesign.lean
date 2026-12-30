import NineTurns
import Seventeen
import UnlimitedPrior

/-! A tenth observation can remove even unbounded integer-turn aliases.
This implication is conditional on alignment. The order of choices
is sampling rate, then extra time, then generating scanner. -/
noncomputable section
namespace Wedge.Tenth
open Set Wedge.AnalyticOptics Wedge.AnalyticOptics.Record Wedge.Sampling
open Wedge.Specialization Wedge.Flow Wedge.GlobalReduction
set_option maxHeartbeats 2000000

theorem countableRivals {s : ℝ} (hs : 0 < s) :
    IsMeagre {x | ¬ (rivals unrestricted (clock s 9) x).Countable} := by
  obtain ⟨G,op,_,dense,fin⟩ := Wedge.Nine.all_turns hs
  apply (thinPlanes.union (edge op)).mono
  intro x large
  by_cases exc : x ∈ exceptionalPlanes
  · exact Or.inl exc
  right
  have h : (rivals unrestricted (clock s 9) x).Nonempty := by
    apply nonempty_iff_ne_empty.mpr
    intro e
    apply large
    rw [e]
    exact countable_empty
  obtain ⟨z,hx,_,_,dx,_⟩ := h
  have ng (i : Fin 3) : 1 < ((unpack x).rotor i).glass := by
    apply lt_of_le_of_ne (hx.2.1 i)
    intro e
    exact exc (Or.inr (mem_iUnion.mpr ⟨i,e.symm⟩))
  refine ⟨dense ⟨dx,ng⟩,?_⟩
  intro hG
  apply large
  apply (fin x hG).mono
  rintro y ⟨_,hy,_,_,dy,e⟩
  exact ⟨dy,hy.2.1,e⟩

theorem unboundedTimes (proof17 : GenericIdentification) (τ : Fin 9 → ℝ)
    (nine : IsMeagre {x | ¬ (rivals unrestricted τ x).Countable}) :
    IsMeagre (failures unrestricted τ) := by
  have small (m : ℕ) : IsMeagre (failures (bounded m) τ) := by
    apply tenthGeneric (locally_bounded m) τ _ (6*(m:ℝ))
    · intro q n pos sn
      exact transferGrid proof17 (fun _ h => h) (bounded_phases m)
        (gridGuide (bounded_rates m) n pos sn)
    · apply nine.mono
      intro x many small
      apply many
      apply small.mono
      rintro y ⟨hx,hy,e⟩
      exact ⟨hx.1,hy.1,e⟩
  rw [failures_eq locally_unrestricted]
  apply (isMeagre_iUnion small).mono
  intro t bad
  change ¬ IsMeagre (exceptions unrestricted τ t) at bad
  by_contra h
  apply bad
  have each (m : ℕ) : IsMeagre (exceptions (bounded m) τ t) := by
    by_contra hm
    apply h
    apply mem_iUnion.mpr
    refine ⟨m,?_⟩
    rw [failures_eq (locally_bounded m)]
    exact hm
  apply (isMeagre_iUnion each).mono
  rintro x ⟨y,⟨hx,hy,same⟩,matchAtTime⟩
  obtain ⟨m,bx,by'⟩ := together hx hy
  exact mem_iUnion.mpr ⟨m,y,⟨bx,by',same⟩,matchAtTime⟩

theorem unlimited (solve : Alignment) {s : ℝ} (hs : 0 < s) :
    IsMeagre (failures unrestricted (clock s 9)) :=
  unboundedTimes (from_axis_problem solve) _ (countableRivals hs)

theorem extra_exposure (solve : Alignment) {s : ℝ} (hs : 0 < s)
    {a b : ℝ} (ab : a < b) :
    ∃ t ∈ Ioo a b, ∃ E : Set Parameters, IsMeagre E ∧
      ∀ x ∈ unrestricted, x ∉ E → x ∈ domain (clock s 9) → valid x t →
      ∀ y ∈ unrestricted, y ∈ domain (clock s 9) → valid y t →
      trace (clock s 9) x = trace (clock s 9) y → posn x t = posn y t → x = y := by
  obtain ⟨t,ti,good⟩ := chooseTenth locally_unrestricted (unlimited solve hs) ab
  refine ⟨t,ti,_,good,?_⟩
  intro x hx ok dx vx y hy dy vy e v
  by_contra ne
  exact ok ⟨y,⟨hx,hy,ne,dx,dy,e⟩,vx,vy,v⟩

#print axioms countableRivals
#print axioms unboundedTimes
#print axioms unlimited
#print axioms extra_exposure
end Wedge.Tenth
