import TenthBaire

/-! Use only auxiliary grids that fit inside an actual interval of
common strict transmission. No continuation through an invalid ray,
choice of square-root branches or identification of the actual times
with the auxiliary grid is required. -/
noncomputable section
open Set Filter Topology TopologicalSpace
namespace Wedge.Tenth

def tick (q : ℚ) (n : ℕ) (k : Fin 17) : ℝ := q + (k.val : ℝ) / n

theorem embedGrid (S : ℝ) {U : Set ℝ} (o : IsOpen U) (h : U.Nonempty) :
    ∃ q : ℚ, ∃ n : ℕ, 0 < (n : ℝ) ∧ S < n ∧ ∀ k, tick q n k ∈ U := by
  obtain ⟨a,b,ab,sub⟩ := o.exists_Ioo_subset h
  obtain ⟨q,aq,qb⟩ := exists_rat_btwn ab
  obtain ⟨n,big⟩ := exists_nat_gt (max S (16/(b-q)))
  obtain ⟨sn,x⟩ := max_lt_iff.mp big
  have d := sub_pos.mpr qb
  have hn : 0 < (n : ℝ) := lt_trans (by positivity : 0 < (16:ℝ)/(b-q)) x
  refine ⟨q,n,hn,sn,?_⟩
  intro k
  apply sub
  have edge := (div_lt_iff₀ d).mp x
  have small : (k.val : ℝ) ≤ 16 := by exact_mod_cast (show k.val ≤ 16 by omega)
  have hr : (k.val : ℝ) / n < b - q := by
    apply (div_lt_iff₀ hn).mpr
    rw [mul_comm]
    exact small.trans_lt edge
  exact ⟨aq.trans_le (le_add_of_nonneg_right (by positivity)),
    by unfold tick; linarith⟩

variable {X : Type} [TopologicalSpace X] [BaireSpace X] [T2Space X]
  [SecondCountableTopology X]

/-- The actual first-nine fiber relation and the time coincidence set
are kept separate. The removed scanners can depend on the grid. -/
def additional (C : X → Set X) (matchAt : X → X → Set ℝ) : Set (X × ℝ) :=
  {p | ∃ y ∈ C p.1, p.2 ∈ matchAt p.1 y}

def gridBad (C : X → Set X) (matchAt : X → X → Set ℝ)
    (q : ℚ) (n : ℕ) : Set X :=
  {x | ∃ y ∈ C x, ∀ k, tick q n k ∈ matchAt x y}

def badTimes (E : Set (X × ℝ)) : Set ℝ :=
  {t | ¬ IsMeagre {x | (x,t) ∈ E}}

theorem thinCompact {A : Set ℝ} (cover : IsSigmaCompact A)
    (empty : interior A = ∅) : IsMeagre A := by
  obtain ⟨K,c,rfl⟩ := cover
  apply isMeagre_iUnion
  intro i
  apply small_closed (c i).isClosed
  exact eq_empty_of_subset_empty ((interior_mono (subset_iUnion K i)).trans (le_of_eq empty))

/-- Even countability of the nine-position fibers suffices. This part
never uses a dimension theorem or the theorem on definability. -/
theorem residualTenth (C : X → Set X) (matchAt : X → X → Set ℝ)
    (cover : IsSigmaCompact (additional C matchAt))
    (times : ∀ x y, IsSigmaCompact (matchAt x y))
    (nine : IsMeagre {x | ¬ (C x).Countable})
    (S : ℝ) (grid : ∀ q : ℚ, ∀ n : ℕ, 0 < (n : ℝ) → S < n →
      IsMeagre (gridBad C matchAt q n)) :
    IsMeagre (badTimes (additional C matchAt)) := by
  let N := {n : ℕ // 0 < (n : ℝ) ∧ S < n}
  have bad : IsMeagre (⋃ q : ℚ, ⋃ n : N, gridBad C matchAt q n.val) :=
    isMeagre_iUnion fun q => isMeagre_iUnion fun n => grid q n.val n.property.1 n.property.2
  apply sparseSlices _ cover
  apply (dense_of_mem_residual (nine.union bad)).mono
  intro x hx
  have ct : (C x).Countable := by
    by_contra h
    exact hx (Or.inl h)
  have thin (y : X) (hy : y ∈ C x) : IsMeagre (matchAt x y) := by
    apply thinCompact (times x y)
    by_contra h
    obtain ⟨q,n,pos,sn,incl⟩ := embedGrid S isOpen_interior (nonempty_iff_ne_empty.mpr h)
    exact hx (Or.inr (mem_iUnion.mpr ⟨q, mem_iUnion.mpr ⟨⟨n,pos,sn⟩,
      y,hy, fun k => interior_subset (incl k)⟩⟩))
  apply no_open
  apply (isMeagre_biUnion ct thin).mono
  rintro t ⟨y,hy,agree⟩
  exact mem_iUnion₂.mpr ⟨y,hy,agree⟩

omit [BaireSpace X] [T2Space X] [SecondCountableTopology X] in
/-- Only one-dimensional tameness of the exceptional times is used.
The hypothesis follows whenever that set is definable in an o-minimal
structure. The argument does not assume a finite set of times. -/
theorem finiteTenth {E : Set (X × ℝ)} (h : IsMeagre (badTimes E))
    (I : Set ℝ) (tame : (I ∩ badTimes E).Infinite →
      (interior (I ∩ badTimes E)).Nonempty) :
    (I ∩ badTimes E).Finite := by
  by_contra inf
  obtain ⟨t,ht⟩ := tame inf
  have emp : interior (I ∩ badTimes E) = ∅ := no_open (h.mono inter_subset_right)
  rw [emp] at ht
  exact ht

#print axioms embedGrid
#print axioms thinCompact
#print axioms residualTenth
#print axioms finiteTenth
end Wedge.Tenth
