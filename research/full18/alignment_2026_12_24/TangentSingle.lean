import Mathlib.RingTheory.AlgebraicIndependent.AlgebraicClosure
import Mathlib.RingTheory.AlgebraicIndependent.TranscendenceBasis
import Mathlib.FieldTheory.IntermediateField.Adjoin.Algebra

noncomputable section
namespace Wedge.Tangent
open IntermediateField

variable {C K : Type} [Field C] [Field K] [Algebra C K]

theorem one_bound (r : Fin 1 → K) :
    Algebra.trdeg C (adjoin C (Set.range r)) ≤ Cardinal.mk (Fin 1) := by
  let L := adjoin C (Set.range r)
  let u : Fin 1 → L := fun i => ⟨r i, subset_adjoin C _ (Set.mem_range_self i)⟩
  let B := adjoin C (Set.range u)
  have le : L ≤ B.map L.val := by
    rw [show B = adjoin C (Set.range u) from rfl, adjoin_map, ← Set.range_comp]
    exact le_rfl
  have ht : adjoin C (Set.range u) = ⊤ := by
    apply top_unique
    intro x _
    obtain ⟨y,hy,e⟩ := (show x.val ∈ B.map L.val from le x.property)
    exact (show y = x from L.val.injective e) ▸ hy
  have : Algebra.IsAlgebraic (Algebra.adjoin C (Set.range u)) L := by
    apply IntermediateField.isAlgebraic_adjoin_iff_top.mp
    rw [ht]
    infer_instance
  exact (Algebra.IsAlgebraic.trdeg_le_cardinalMk C (Set.range u)).trans Cardinal.mk_range_le

/-- A transcendental element algebraic over a simple extension can replace its generator. -/
theorem one_exchange {r y : Fin 1 → K} (ind : AlgebraicIndependent C y)
    (hy : ∀ i, IsAlgebraic (adjoin C (Set.range r)) (y i))
    {z : K} (hz : IsAlgebraic (adjoin C (Set.range r)) z) :
    IsAlgebraic (adjoin C (Set.range y)) z := by
  let L := adjoin C (Set.range r)
  let E := algebraicClosure L K
  have b : Algebra.trdeg C E ≤ Cardinal.mk (Fin 1) := by
    have hzero : Algebra.trdeg L E = 0 := by apply trdeg_eq_zero
    rw [← trdeg_add_eq C L,hzero, add_zero]
    exact one_bound r
  by_contra h
  have notAlg := mt IntermediateField.isAlgebraic_adjoin_iff.mpr h
  have big : AlgebraicIndependent C (fun o : Option (Fin 1) => o.elim z y) :=
    AlgebraicIndependent.option_iff.mpr ⟨ind,notAlg⟩
  let u : Option (Fin 1) → E := fun o => o.elim
    ⟨z,mem_algebraicClosure_iff.mpr hz⟩
    (fun i => ⟨y i,mem_algebraicClosure_iff.mpr (hy i)⟩)
  have uh : AlgebraicIndependent C u := by
    apply AlgebraicIndependent.of_comp (E.val.restrictScalars C)
    have e : (E.val.restrictScalars C) ∘ u = fun o : Option (Fin 1) => o.elim z y := by
      funext o
      cases o <;> rfl
    rw [e]
    exact big
  have impossible := uh.cardinalMk_le_trdeg.trans b
  obtain ⟨f⟩ : Nonempty (Option (Fin 1) ↪ Fin 1) := impossible
  have k := Fintype.card_le_of_injective f f.injective
  simp at k


theorem replace_generator {r y z : K} (ty : Transcendental C y)
    (a : IsAlgebraic C⟮r⟯ y) (b : IsAlgebraic C⟮r⟯ z) : IsAlgebraic C⟮y⟯ z := by
  let x : Fin 1 → K := fun _ => y
  let w : Fin 1 → K := fun _ => r
  have h : AlgebraicIndependent C x := by
    apply (AlgebraicIndependent.iff_transcendental_adjoin_image 0).mpr
    have eq : ({0}ᶜ : Set (Fin 1)) = ∅ := by ext i; fin_cases i; simp
    have : IsEmpty {j : Fin 1 // j ≠ 0} := ⟨fun j => j.property (Subsingleton.elim _ _)⟩
    refine ⟨algebraicIndependent_empty_type,?_⟩
    rw [eq,Set.image_empty]
    intro a'
    have h' := IntermediateField.isAlgebraic_adjoin_iff.mpr a'
    rw [IntermediateField.adjoin_empty] at h'
    exact ty (h'.restrictScalars C)
  have ew : Set.range w = {r} := by ext i; simp [w]
  have ex : Set.range x = {y} := by ext i; simp [x]
  have m : ∀ i, IsAlgebraic (adjoin C (Set.range w)) (x i) := by rw [ew]; exact fun _ => a
  have n : IsAlgebraic (adjoin C (Set.range w)) z := by rw [ew]; exact b
  rw [← ex]
  exact one_exchange h m n
#print axioms replace_generator
#print axioms one_bound
#print axioms one_exchange
end Wedge.Tangent
end
