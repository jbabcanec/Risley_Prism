import MixedOrbit

/-! Explicit transport of algebraicity between coefficient fields
inside a single ambient field. -/
noncomputable section
namespace Wedge.Mixed
open Wedge.Cover Wedge.Flow Wedge.Graph Wedge.LastAxis Wedge.Angular Wedge.Terminal
open Wedge.OpticalDescent Wedge.Radicals Wedge.Ordered Wedge.Impact Wedge.Spatial
local notation "Diff" => Wedge.EulerExponents.Derivation
set_option maxHeartbeats 2400000
set_option maxRecDepth 4500
variable {L : Type} [Field L]

open IntermediateField
open scoped IntermediateField
variable {A B : Type} [Field A] [Field B]

theorem alg_transport [Algebra A L] [Algebra B L] (σ : L →+* L)
    (sub : ∀ z : A, ∃ w : B, algebraMap B L w = σ (algebraMap A L z))
    {x : L} (hx : IsAlgebraic A x) : IsAlgebraic B (σ x) := by
  choose j e using sub
  have inj := (algebraMap B L).injective
  let f : A →+* B :=
    { toFun := j
      map_zero' := inj (by rw [e,map_zero,map_zero,map_zero])
      map_one' := inj (by rw [e,map_one,map_one,map_one])
      map_mul' := fun a b => inj (by rw [e,map_mul,map_mul,map_mul,e,e])
      map_add' := fun a b => inj (by rw [e,map_add,map_add,map_add,e,e]) }
  obtain ⟨p,hp,root⟩ := hx
  refine ⟨p.map f,Polynomial.map_ne_zero hp,?_⟩
  have eq : (algebraMap B L).comp f = σ.comp (algebraMap A L) := RingHom.ext e
  rw [Polynomial.aeval_def,Polynomial.eval₂_map,eq,← Polynomial.hom_eval₂]
  rw [← Polynomial.aeval_def,root,map_zero]

theorem alg_contains [Algebra A L] [Algebra B L]
    (sub : ∀ z : A, ∃ w : B, algebraMap B L w = algebraMap A L z)
    {x : L} (hx : IsAlgebraic A x) : IsAlgebraic B x :=
  alg_transport (RingHom.id L) sub hx

theorem alg_subfield {F G : Subfield L} (sub : F ≤ G) {x : L}
    (hx : IsAlgebraic F x) : IsAlgebraic G x :=
  alg_contains (fun z : F => ⟨⟨(z:L),sub z.property⟩,rfl⟩) hx

theorem shift_subfield {F G : Subfield L} (σ : L →+* L)
    (sub : ∀ z ∈ F, σ z ∈ G) {x : L} (hx : IsAlgebraic F x) : IsAlgebraic G (σ x) :=
  alg_transport σ (fun z : F => ⟨⟨_,sub z z.property⟩,rfl⟩) hx

theorem field_mem {K : Subfield L} [IsAlgClosed K] {x : L} (hx : IsAlgebraic K x) :
    x ∈ K := by
  obtain ⟨z,hz⟩ := constant_of_algebraic hx
  rw [← hz]
  exact z.property

#print axioms alg_transport
#print axioms alg_contains
#print axioms alg_subfield
#print axioms shift_subfield
#print axioms field_mem
end Wedge.Mixed
