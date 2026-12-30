import GlassLevels

/-! Finite ramification for split quadratic factors in a fresh wedge
variable g. Here K holds the earlier optical functions, and RatFunc.X
denotes g, not the phase. This is a different choice of transcendence
coordinate than in GlassLevels. -/

noncomputable section
namespace Wedge.SplitLevels
open Polynomial Wedge.RotorRadical Wedge.GlassLevels
variable {K : Type} [Field K]

def splitRad (v x y : K) := RatFunc.C v * rad x * rad y

/-- Two split quadratic classes sharing a character must have the same
two roots as unordered sets. Only membership of the first root is needed. -/
theorem sharedRoot {v x y w s t : K} (nv : v ≠ 0) (nw : w ≠ 0) (xy : x ≠ y)
    (z : RatFunc K) (eq : z*z = splitRad v x y * splitRad w s t) :
    x = s ∨ x = t := by
  by_contra h
  have xs : x ≠ s := fun e => h (.inl e)
  have xt : x ≠ t := fun e => h (.inr e)
  let P := C v * (C x - X) * (C y - X) * (C w * (C s - X) * (C t - X))
  have root : P.eval x = 0 := by simp [P]
  have simple : (derivative P).eval x ≠ 0 := by
    have e : (derivative P).eval x = (-v)*(y-x)*(w*(s-x)*(t-x)) := by
      simp only [P,derivative_mul,map_sub,derivative_X,derivative_C,eval_add,eval_mul,
        eval_sub,eval_zero,eval_one,eval_C,eval_X]
      ring
    rw [e]
    exact mul_ne_zero (mul_ne_zero (neg_ne_zero.mpr nv) (sub_ne_zero.mpr (Ne.symm xy)))
      (mul_ne_zero (mul_ne_zero nw (sub_ne_zero.mpr (Ne.symm xs))) (sub_ne_zero.mpr (Ne.symm xt)))
  have den : algebraMap K[X] (RatFunc K) z.denom ≠ 0 :=
    fun e => z.denom_ne_zero (RatFunc.algebraMap_injective K (e.trans (map_zero _).symm))
  have num : algebraMap K[X] (RatFunc K) z.num =
      z * algebraMap K[X] (RatFunc K) z.denom :=
    (div_eq_iff den).mp z.num_div_denom
  have clear : algebraMap K[X] (RatFunc K) P = z*z := by
    rw [eq]
    simp only [P,splitRad,rad,map_mul,map_sub,RatFunc.algebraMap_X,RatFunc.algebraMap_C]
  apply simpleNotSquare root simple (p:=z.num) z.denom_ne_zero
  apply RatFunc.algebraMap_injective K
  rw [map_mul,map_mul,clear,map_mul,num]
  ring

def bad (K E : Type) [Field K] [Field E] [Algebra (RatFunc K) E] : Set K :=
  {x | ∃ v y : K, v ≠ 0 ∧ x ≠ y ∧ ∃ z : E,
    z*z = algebraMap (RatFunc K) E (splitRad v x y)}

theorem finiteBadGalois (K E : Type) [Field K] [Field E] [Algebra (RatFunc K) E]
    [FiniteDimensional (RatFunc K) E] [IsGalois (RatFunc K) E] :
    (bad K E).Finite := by
  classical
  let fiber := fun χ : Set (E ≃ₐ[RatFunc K] E) => {x : K | ∃ v y : K,
    v ≠ 0 ∧ x ≠ y ∧ ∃ z : E, z*z = algebraMap (RatFunc K) E (splitRad v x y) ∧
    {σ : E ≃ₐ[RatFunc K] E | σ z = z} = χ}
  have small : ∀ χ, (fiber χ).Finite := by
    intro χ
    by_cases h : (fiber χ).Nonempty
    · obtain ⟨s,w,t,nw,_,u,hu,χu⟩ := h
      apply ((Set.finite_singleton t).insert s).subset
      rintro x ⟨v,y,nv,xy,z,hz,χz⟩
      have same : ∀ σ : E ≃ₐ[RatFunc K] E, σ z = z ↔ σ u = u :=
        fun σ => Set.ext_iff.mp (χz.trans χu.symm) σ
      obtain ⟨r,hr⟩ := sameCharacter hz hu same
      exact sharedRoot nv nw xy r hr
    · rw [Set.not_nonempty_iff_eq_empty.mp h]
      exact Set.finite_empty
  apply (Set.finite_iUnion small).subset
  rintro x ⟨v,y,nv,xy,z,hz⟩
  exact Set.mem_iUnion.mpr ⟨_,v,y,nv,xy,z,hz,rfl⟩

theorem finiteBad (K E : Type) [Field K] [CharZero K]
    [Field E] [Algebra (RatFunc K) E] [FiniteDimensional (RatFunc K) E] :
    (bad K E).Finite := by
  let Ω := AlgebraicClosure (RatFunc K)
  let T := IntermediateField.normalClosure (RatFunc K) E Ω
  let emb : E →ₐ[RatFunc K] T :=
    (normalClosure.algHomEquiv (RatFunc K) E Ω).symm IsAlgClosed.lift
  have : Normal (RatFunc K) T := normalClosure.normal _ _ _
  have : FiniteDimensional (RatFunc K) T := normalClosure.is_finiteDimensional _ _ _
  have : IsGalois (RatFunc K) T := IsGalois.mk
  apply (finiteBadGalois K T).subset
  rintro c ⟨v,y,nv,cy,z,hz⟩
  exact ⟨v,y,nv,cy,emb z,by rw [← map_mul,hz,emb.commutes]⟩

#print axioms finiteBad

section
variable {E L : Type} [Field E] [Field L] [Algebra (RatFunc K) E]

def rootsOrbit (E : Type) [Field E] [Algebra (RatFunc K) E] (x : K) : Set K :=
  {s | ∃ (σ : E ≃+* E) (τ : K ≃+* K), τ x = s ∧
    σ (algebraMap (RatFunc K) E RatFunc.X) = algebraMap (RatFunc K) E RatFunc.X ∧
    ∀ a : K, σ (algebraMap (RatFunc K) E (RatFunc.C a)) =
      algebraMap (RatFunc K) E (RatFunc.C (τ a))}

variable [CharZero K] [FiniteDimensional (RatFunc K) E]

/-- If the root has infinitely many images under symmetries that fix
the wedge variable, no such square root lies in E. -/
theorem movingRoot {x : K} (orbit : (rootsOrbit E x).Infinite) :
    x ∉ bad K E := by
  rintro ⟨v,y,nv,xy,z,hz⟩
  apply orbit
  apply (finiteBad K E).subset
  rintro s ⟨σ,τ,rfl,hX,hC⟩
  exact ⟨τ v,τ y,(map_ne_zero τ).mpr nv,τ.injective.ne xy,σ z,by
    rw [← map_mul,hz]
    simp only [splitRad,rad,map_mul,map_sub,hX,hC]⟩

open Wedge.Terminal Wedge.Radicals Wedge.LastAxis

/-- The split optical factorization expressed in the new coordinate.
The ambient subfield B embeds in a single finite extension E of K(g).
An orbit assumption is needed for just one moving root. -/
theorem excludeExit {x y v : K} (φ : E →+* L) (B : Base L)
    (inside : ∀ r, B.mem r → ∃ z : E, φ z = r)
    (nv : v ≠ 0) (xy : x ≠ y) (orbit : (rootsOrbit E x).Infinite)
    {R : L} (eq : R*R = φ (algebraMap (RatFunc K) E (splitRad v x y))) :
    ¬ B.mem R := by
  intro hr
  obtain ⟨z,hz⟩ := inside _ hr
  exact movingRoot orbit ⟨v,y,nv,xy,z,φ.injective (by rw [map_mul,hz,eq])⟩

end
#print axioms movingRoot
#print axioms excludeExit

end Wedge.SplitLevels
