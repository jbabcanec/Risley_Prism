import TenthIncidence

/-! Upper-bound reduction for paired tenth readings. The first nine
times can be arbitrary. The hypotheses are stated on the scanner
parameters, including any alternative in the comparison prior. -/
noncomputable section
open Set TopologicalSpace
namespace Wedge.Tenth
open Wedge.AnalyticOptics Wedge.AnalyticOptics.Record
set_option maxHeartbeats 1200000

def exceptions (P : Set Parameters) (τ : Fin 9 → ℝ) (t : ℝ) : Set Parameters :=
  {x | ∃ y ∈ rivals P τ x, t ∈ matchAt x y}

def failures (P : Set Parameters) (τ : Fin 9 → ℝ) : Set ℝ :=
  {t | (interior (exceptions P τ t)).Nonempty}

def gridExceptions (P : Set Parameters) (q : ℚ) (n : ℕ) : Set Parameters :=
  {x | x ∈ P ∧ x ∈ domain (tick q n) ∧ ∃ y ∈ P, y ∈ domain (tick q n) ∧
    x ≠ y ∧ trace (tick q n) x = trace (tick q n) y}

/-- The first nine readings play no role in this inclusion. -/
theorem gridSubset (P : Set Parameters) (τ : Fin 9 → ℝ) (q : ℚ) (n : ℕ) :
    gridBad (rivals P τ) matchAt q n ⊆ gridExceptions P q n := by
  rintro x ⟨y,⟨hx,hy,d,dx,dy,_⟩,ties⟩
  refine ⟨hx,⟨dx.chart,fun i => (ties i).1.2⟩, y,hy,
    ⟨dy.chart,fun i => (ties i).2.1.2⟩, d,?_⟩
  funext i
  exact (ties i).2.2

/-- The bad-time predicate can be stated solely with ordinary interiors,
rather than with category quantification or dimensions. -/
theorem failures_eq {P : Set Parameters} (prior : IsLocallyClosed P) (τ : Fin 9 → ℝ) :
    failures P τ = badTimes (additional (rivals P τ) matchAt) := by
  obtain ⟨K,c,eq⟩ := snellCover prior τ
  ext t
  change (interior (exceptions P τ t)).Nonempty ↔ ¬ IsMeagre (exceptions P τ t)
  constructor
  · intro h hm
    exact h.ne_empty (no_open hm)
  · intro bad
    apply nonempty_iff_ne_empty.mpr
    intro emp
    apply bad
    let A (i : ℕ) := {x : Parameters | (x,t) ∈ K i}
    have iden : exceptions P τ t = ⋃ i, A i := by
      ext x
      change (x,t) ∈ additional (rivals P τ) matchAt ↔ x ∈ ⋃ i, A i
      rw [← eq]
      simp only [mem_iUnion,A,mem_ofPred_eq]
    rw [iden] at emp ⊢
    apply isMeagre_iUnion
    intro i
    apply small_closed ((c i).isClosed.preimage (continuous_id.prodMk continuous_const))
    exact eq_empty_of_subset_empty ((interior_mono (subset_iUnion A i)).trans (le_of_eq emp))

/-- Countability of alternatives outside a meagre set and uniqueness
on sufficiently fast auxiliary grids suffice for a residual set of
tenth times. Every auxiliary tick is a strict real sample. -/
theorem tenthGeneric {P : Set Parameters} (prior : IsLocallyClosed P) (τ : Fin 9 → ℝ)
    (nine : IsMeagre {x | ¬ (rivals P τ x).Countable})
    (S : ℝ) (grid : ∀ q : ℚ, ∀ n : ℕ, 0 < (n : ℝ) → S < n →
      IsMeagre (gridExceptions P q n)) :
    IsMeagre (failures P τ) := by
  rw [failures_eq prior]
  exact residualTenth _ _ (snellCover prior τ) timeCover nine S
    (fun q n pos sn => (grid q n pos sn).mono (gridSubset P τ q n))

theorem chooseTenth {P : Set Parameters} {τ : Fin 9 → ℝ} (prior : IsLocallyClosed P)
    (generic : IsMeagre (failures P τ)) {a b : ℝ} (lt : a < b) :
    ∃ t ∈ Ioo a b, IsMeagre (exceptions P τ t) := by
  rw [failures_eq prior] at generic
  obtain ⟨t,good,inside⟩ := (dense_of_mem_residual generic).exists_mem_open isOpen_Ioo
    (nonempty_Ioo.mpr lt)
  exact ⟨t,inside,Classical.byContradiction good⟩

/-- The finite list of bad times does not depend on the scanner. A
one-dimensional tameness theorem for the indicated subset of time is
still needed. The result is in the sense of Baire category. -/
theorem tenthUpper {P : Set Parameters} (prior : IsLocallyClosed P) (τ : Fin 9 → ℝ)
    (nine : IsMeagre {x | ¬ (rivals P τ x).Countable})
    (S : ℝ) (grid : ∀ q : ℚ, ∀ n : ℕ, 0 < (n : ℝ) → S < n →
      IsMeagre (gridExceptions P q n))
    (I : Set ℝ) (tame : (I ∩ failures P τ).Infinite → (interior (I ∩ failures P τ)).Nonempty) :
    ∃ T : Set ℝ, T.Finite ∧ T ⊆ I ∧ ∀ t ∈ I, t ∉ T →
      ∃ E : Set Parameters, IsMeagre E ∧
        ∀ x ∈ P, x ∉ E → x ∈ domain τ → valid x t →
        ∀ y ∈ P, y ∈ domain τ → valid y t →
        trace τ x = trace τ y → posn x t = posn y t → x = y := by
  have generic := tenthGeneric prior τ nine S grid
  rw [failures_eq prior] at generic tame
  refine ⟨_,finiteTenth generic I tame,inter_subset_left,?_⟩
  intro t ti ok
  have small : IsMeagre (exceptions P τ t) := by
    by_contra bad
    exact ok ⟨ti,bad⟩
  refine ⟨_,small,?_⟩
  intro x hx good dx vx y hy dy vy e s
  by_contra d
  exact good ⟨y,⟨hx,hy,d,dx,dy,e⟩,vx,vy,s⟩

#print axioms gridSubset
#print axioms failures_eq
#print axioms tenthGeneric
#print axioms chooseTenth
#print axioms tenthUpper
end Wedge.Tenth
