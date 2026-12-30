import Mathlib.RingTheory.AlgebraicIndependent.AlgebraicClosure
import Mathlib.RingTheory.AlgebraicIndependent.TranscendenceBasis
import Mathlib.FieldTheory.IntermediateField.Adjoin.Algebra

noncomputable section
namespace Wedge.Graph
open IntermediateField

variable {C K : Type} [Field C] [Field K] [Algebra C K]

theorem trdeg_bound (r : Fin 18 → K) :
    Algebra.trdeg C (adjoin C (Set.range r)) ≤ Cardinal.mk (Fin 18) := by
  let L := adjoin C (Set.range r)
  let u : Fin 18 → L := fun i => ⟨r i, subset_adjoin C _ (Set.mem_range_self i)⟩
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

/-- A second independent eighteen-tuple in the algebraic closure of an
eighteen-generator field also controls every algebraic element. -/
theorem exchange {r y : Fin 18 → K} (ind : AlgebraicIndependent C y)
    (hy : ∀ i, IsAlgebraic (adjoin C (Set.range r)) (y i))
    {z : K} (hz : IsAlgebraic (adjoin C (Set.range r)) z) :
    IsAlgebraic (adjoin C (Set.range y)) z := by
  let L := adjoin C (Set.range r)
  let E := algebraicClosure L K
  have b : Algebra.trdeg C E ≤ Cardinal.mk (Fin 18) := by
    have hzero : Algebra.trdeg L E = 0 := by apply trdeg_eq_zero
    rw [← trdeg_add_eq C L,hzero, add_zero]
    exact trdeg_bound r
  by_contra h
  have notAlg := mt IntermediateField.isAlgebraic_adjoin_iff.mpr h
  have big : AlgebraicIndependent C (fun o : Option (Fin 18) => o.elim z y) :=
    AlgebraicIndependent.option_iff.mpr ⟨ind,notAlg⟩
  let u : Option (Fin 18) → E := fun o => o.elim
    ⟨z,mem_algebraicClosure_iff.mpr hz⟩
    (fun i => ⟨y i,mem_algebraicClosure_iff.mpr (hy i)⟩)
  have uh : AlgebraicIndependent C u := by
    apply AlgebraicIndependent.of_comp (E.val.restrictScalars C)
    have e : (E.val.restrictScalars C) ∘ u = fun o : Option (Fin 18) => o.elim z y := by
      funext o
      cases o <;> rfl
    rw [e]
    exact big
  have impossible := uh.cardinalMk_le_trdeg.trans b
  obtain ⟨f⟩ : Nonempty (Option (Fin 18) ↪ Fin 18) := impossible
  have k := Fintype.card_le_of_injective f f.injective
  simp at k

#print axioms trdeg_bound
#print axioms exchange
end Wedge.Graph
end
