import TangentZorn
import Mathlib.RingTheory.Smooth.Field
import Mathlib.Algebra.TrivSqZeroExt.Basic

/-! Lift a first jet along the dual-number projection. Formal
smoothness is obtained by choosing a transcendence basis. -/
noncomputable section
namespace Wedge.Tangent
open Algebra TrivSqZeroExt
local notation "Diff" => Wedge.EulerExponents.Derivation
variable {K : Type} [Field K]
set_option maxHeartbeats 1800000
set_option maxRecDepth 4500

def jet (x v : K) : TrivSqZeroExt K K := inl x + inr v
@[simp] theorem jet_fst (x v : K) : (jet x v).fst = x := by simp [jet]
@[simp] theorem jet_snd (x v : K) : (jet x v).snd = v := by simp [jet]

theorem prod_snd (x y : TrivSqZeroExt K K) :
    (x*y).snd = x.snd*y.fst+x.fst*y.snd := by
  rw [snd_mul,add_comm]
  rfl

namespace Partial
variable {P : Set (K × K)} (p : Partial P)

def lifted : p.field →+* TrivSqZeroExt K K where
  toFun x := jet x.val (p.slope x)
  map_one' := by
    apply TrivSqZeroExt.ext
    · simp
    · simpa only [jet_snd,snd_one] using p.unique (p.graph 1) p.one
  map_zero' := by
    apply TrivSqZeroExt.ext
    · simp
    · simpa only [jet_snd,snd_zero] using p.unique (p.graph 0) p.zero
  map_add' x y := by
    apply TrivSqZeroExt.ext
    · simp
    · simp only [jet_snd,snd_add]
      exact p.unique (p.graph _) (p.add (p.graph x) (p.graph y))
  map_mul' x y := by
    apply TrivSqZeroExt.ext
    · simp
    · simp only [prod_snd,jet_fst,jet_snd]
      exact p.unique (p.graph _) (p.mul (p.graph x) (p.graph y))

theorem extend [CharZero K] (q : Partial P) :
    ∃ D : Diff K, ∀ x v, (x,v) ∈ P → D.D x = v := by
  let F := q.field
  let B := TrivSqZeroExt K K
  let : Algebra F B := q.lifted.toAlgebra
  let pr : B →ₐ[F] K := {
    (TrivSqZeroExt.fstHom K K K).toRingHom with
    commutes' := fun x => jet_fst x.val (q.slope x) }
  have surj : Function.Surjective pr := fun x => ⟨jet x 0,jet_fst x 0⟩
  have nil : IsNilpotent (RingHom.ker pr.toRingHom) := by
    refine ⟨2,?_⟩
    change (RingHom.ker pr.toRingHom : Ideal B) ^ (2:ℕ) = (⊥ : Ideal B)
    refine (_root_.pow_two (RingHom.ker pr.toRingHom : Ideal B)).trans ?_
    apply le_bot_iff.mp
    apply Ideal.mul_le.mpr
    intro x hx y hy
    change x.fst = 0 at hx
    change y.fst = 0 at hy
    change x*y = (0 : TrivSqZeroExt K K)
    apply TrivSqZeroExt.ext
    · rw [fst_mul,hx,zero_mul,fst_zero]
    · rw [prod_snd,hx,hy,mul_zero,zero_mul,zero_add,snd_zero]
  have smooth : FormallySmooth F K := by
    obtain ⟨s,hs⟩ := exists_isTranscendenceBasis F K
    have := hs.isAlgebraic_field
    exact FormallySmooth.of_algebraicIndependent_of_isSeparable hs.1
  let f := FormallySmooth.liftOfSurjective (AlgHom.id F K) pr surj nil
  have first (x : K) : (f x).fst = x :=
    FormallySmooth.liftOfSurjective_apply (AlgHom.id F K) pr surj nil x
  refine ⟨⟨fun x => (f x).snd,?_,?_⟩,?_⟩
  · intro x y
    rw [map_add,snd_add]
  · intro x y
    rw [map_mul,prod_snd,first,first]
  · intro x v h
    let a : F := ⟨x,⟨v,h⟩⟩
    have e : f x = jet x (q.slope a) := f.commutes a
    exact (congrArg TrivSqZeroExt.snd e).trans
      ((jet_snd _ _).trans (q.unique (q.graph a) h))

#print axioms lifted
#print axioms extend
end Partial
end Wedge.Tangent
