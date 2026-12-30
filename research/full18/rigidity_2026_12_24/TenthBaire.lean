import SamplingClock
import Mathlib.Topology.Baire.Lemmas
import Mathlib.Topology.Baire.CompleteMetrizable
import Mathlib.Topology.LocallyClosed
import Mathlib.Topology.Compactness.SigmaCompact
import Mathlib.Topology.Separation.GDelta

/-! A Baire argument exchanging the quantifiers over input and time.
A countable union of closed incidence sets suffices. -/
noncomputable section
open Set Filter Topology TopologicalSpace
namespace Wedge.Tenth
variable {X : Type} [TopologicalSpace X] [BaireSpace X]
variable {A : Set X}

theorem no_open (h : IsMeagre A) : interior A = ∅ := by
  apply interior_eq_empty_iff_dense_compl.mpr
  exact dense_of_mem_residual h

omit [BaireSpace X] in
theorem small_closed (h : IsClosed A) (e : interior A = ∅) : IsMeagre A := by
  apply IsNowhereDense.isMeagre
  change interior (closure A) = ∅
  rwa [h.closure_eq]

omit [BaireSpace X] in
theorem vertex {C : Set (X × ℝ)} (h : IsClosed C) (U : Set X) :
    IsClosed {t | ∀ x ∈ U, (x,t) ∈ C} := by
  simp only [ofPred_forall]
  exact isClosed_iInter fun x => isClosed_iInter fun _ =>
    h.preimage (continuous_const.prodMk continuous_id)

variable [SecondCountableTopology X] [T2Space X]

omit [BaireSpace X] in
/-- In a countable union of compact sets, having many ambiguous scanners
for many times forces a patch of persistent coincidences. -/
theorem sparseSlices (E : Set (X × ℝ)) (cover : IsSigmaCompact E)
    (thin : Dense {x | interior {t | (x,t) ∈ E} = ∅}) :
    IsMeagre {t | ¬ IsMeagre {x | (x,t) ∈ E}} := by
  obtain ⟨K,hK,rfl⟩ := cover
  obtain ⟨B,ct,ne,base⟩ := exists_countable_basis X
  let bad (j : ℕ) (U : Set X) := {t | ∀ x ∈ U, (x,t) ∈ K j}
  have small (j : ℕ) (U : Set X) (hU : U ∈ B) : IsMeagre (bad j U) := by
    have hne : U.Nonempty := nonempty_iff_ne_empty.mpr (fun e => ne (e ▸ hU))
    obtain ⟨x,hx,u⟩ := thin.exists_mem_open (base.isOpen hU) hne
    apply small_closed (vertex (hK j).isClosed U)
    refine Set.eq_empty_of_subset_empty ?_
    have sub : bad j U ⊆ {t | (x,t) ∈ ⋃ k, K k} :=
      fun _ ht => mem_iUnion.mpr ⟨j,ht x u⟩
    exact (interior_mono sub).trans (le_of_eq hx)
  have allSmall : IsMeagre (⋃ j, ⋃ U ∈ B, bad j U) :=
    isMeagre_iUnion (fun j => isMeagre_biUnion ct (small j))
  apply allSmall.mono
  intro t ht
  by_contra no
  apply ht
  have row (j : ℕ) : IsMeagre {x | (x,t) ∈ K j} := by
    apply small_closed ((hK j).isClosed.preimage (continuous_id.prodMk continuous_const))
    by_contra e
    obtain ⟨x,hx⟩ := nonempty_iff_ne_empty.mpr e
    obtain ⟨U,hU,_,sub⟩ := base.exists_subset_of_mem_open hx isOpen_interior
    exact no (mem_iUnion.mpr ⟨j,mem_iUnion₂.mpr ⟨U,hU,
      fun _ hu => interior_subset (s := {x | (x,t) ∈ K j}) (sub hu)⟩⟩)
  apply (isMeagre_iUnion row).mono
  intro x hx
  obtain ⟨j,hj⟩ := mem_iUnion.mp hx
  exact mem_iUnion.mpr ⟨j,hj⟩

#print axioms no_open
#print axioms small_closed
#print axioms vertex
#print axioms sparseSlices
end Wedge.Tenth
