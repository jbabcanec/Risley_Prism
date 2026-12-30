import Mathlib.RingTheory.TensorProduct.Nontrivial
import Mathlib.RingTheory.Ideal.Quotient.Operations
import Descent
open scoped TensorProduct

/-! Amalgamating two embeddings of a field. A maximal ideal of the
tensor product gives a common field. Repeating the construction permits
two embeddings of a larger ambient field with prescribed restrictions. -/
noncomputable section
namespace Wedge.Paired
set_option maxHeartbeats 2000000
set_option maxRecDepth 4000
variable {F X Y : Type} [Field F] [Field X] [Field Y]

theorem amalgamate (i : F →+* X) (j : F →+* Y) :
    ∃ (E : Type) (_ : Field E), ∃ (u : X →+* E) (v : Y →+* E),
      ∀ a : F, u (i a) = v (j a) := by
  let : Algebra F X := i.toAlgebra
  let : Algebra F Y := j.toAlgebra
  let U : X →ₐ[F] X ⊗[F] Y := Algebra.TensorProduct.includeLeft
  let V : Y →ₐ[F] X ⊗[F] Y := Algebra.TensorProduct.includeRight
  obtain ⟨M,hm⟩ := Ideal.exists_maximal (X ⊗[F] Y)
  let : Field ((X ⊗[F] Y) ⧸ M) := Ideal.Quotient.field M
  let p := Ideal.Quotient.mk M
  refine ⟨_,inferInstance,p.comp U.toRingHom,p.comp V.toRingHom,?_⟩
  intro a
  exact congrArg p ((U.commutes a).trans (V.commutes a).symm)

theorem common_field (i : F →+* X) (f g : F →+* Y) :
    ∃ (E : Type) (_ : Field E) (_ : IsAlgClosed E),
      ∃ (u v : X →+* E) (e : Y →+* E),
        (∀ a : F, u (i a) = e (f a)) ∧ (∀ a : F, v (i a) = e (g a)) := by
  obtain ⟨L,hL,u,e,a⟩ := amalgamate i f
  obtain ⟨M,hM,v,j,b⟩ := amalgamate i (e.comp g)
  let p := algebraMap M (AlgebraicClosure M)
  refine ⟨AlgebraicClosure M,inferInstance,inferInstance,
    p.comp (j.comp u),p.comp v,p.comp (j.comp e),?_,?_⟩
  · exact fun t => congrArg p (congrArg j (a t))
  · exact fun t => congrArg p (b t)

#print axioms amalgamate
#print axioms common_field
end Wedge.Paired
