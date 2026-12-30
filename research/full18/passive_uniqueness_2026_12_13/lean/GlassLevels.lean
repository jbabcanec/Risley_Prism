import RotorRadical
import RadicalTower
import Mathlib.FieldTheory.Galois.Basic
import Mathlib.FieldTheory.Normal.Closure
import Mathlib.FieldTheory.IsAlgClosed.AlgebraicClosure

/-! Moving upstream rays: finitely many exceptional glass levels.
Use the nonconstant squared momentum A as a rational coordinate.
The chosen extension over K(A) can be any finite separable extension.
Two distinct levels have products with simple zeros, so their square
roots cannot give the same sign character in a finite Galois closure. -/

noncomputable section
namespace Wedge.GlassLevels
open Polynomial Wedge.RotorRadical

variable {K : Type} [Field K]

def rad (c : K) := RatFunc.C c - RatFunc.X

theorem distinctLevels {c d : K} (ne : c ≠ d) (y : RatFunc K) :
    y*y ≠ rad c * rad d := by
  intro eq
  let P := (C c - X)*(C d - X)
  have root : P.eval c = 0 := by simp [P]
  have simple : (derivative P).eval c ≠ 0 := by
    have e : (derivative P).eval c = c - d := by
      simp only [P,derivative_mul,map_sub,derivative_X,derivative_C,eval_add,eval_mul,
        eval_sub,eval_zero,eval_one,eval_C,eval_X]
      ring
    rw [e]
    exact sub_ne_zero.mpr ne
  have den : algebraMap K[X] (RatFunc K) y.denom ≠ 0 :=
    fun e => y.denom_ne_zero (RatFunc.algebraMap_injective K (e.trans (map_zero _).symm))
  have num : algebraMap K[X] (RatFunc K) y.num =
      y * algebraMap K[X] (RatFunc K) y.denom :=
    (div_eq_iff den).mp y.num_div_denom
  have clear : algebraMap K[X] (RatFunc K) P = y*y := by
    rw [eq]
    simp only [P,rad,map_mul,map_sub,RatFunc.algebraMap_X,RatFunc.algebraMap_C]
  apply simpleNotSquare root simple (p:=y.num) y.denom_ne_zero
  apply RatFunc.algebraMap_injective K
  rw [map_mul,map_mul,clear,map_mul,num]
  ring

section
variable {F E : Type} [Field F] [Field E] [Algebra F E]

theorem flip {x : E} {c : F} (h : x*x = algebraMap F E c)
    (σ : E ≃ₐ[F] E) (move : σ x ≠ x) : σ x = -x := by
  have other : σ x * σ x = x*x := by
    rw [← map_mul,h,σ.commutes]
  have diff : (σ x - x)*(σ x + x) = 0 := by grind only
  exact eq_neg_of_add_eq_zero_left ((mul_eq_zero.mp diff).resolve_left (sub_ne_zero.mpr move))

theorem sameCharacter [FiniteDimensional F E] [IsGalois F E]
    {x y : E} {c d : F} (hx : x*x = algebraMap F E c) (hy : y*y = algebraMap F E d)
    (same : ∀ σ : E ≃ₐ[F] E, σ x = x ↔ σ y = y) : ∃ z : F, z*z = c*d := by
  have fixed : x*y ∈ Set.range (algebraMap F E) := by
    apply (IsGalois.mem_range_algebraMap_iff_fixed (F:=F) (x*y)).mpr
    intro σ
    rw [map_mul]
    by_cases h : σ x = x
    · rw [h,(same σ).mp h]
    rw [flip hx σ h,flip hy σ (mt (same σ).mpr h),neg_mul_neg]
  obtain ⟨z,hz⟩ := fixed
  refine ⟨z,?_⟩
  apply (algebraMap F E).injective
  rw [map_mul,map_mul,hz,← hx,← hy]
  ring

end

def exceptional (K E : Type) [Field K] [Field E] [Algebra (RatFunc K) E] : Set K :=
  {c | ∃ y : E, y*y = algebraMap (RatFunc K) E (rad c)}

theorem finiteGalois (K E : Type) [Field K] [Field E] [Algebra (RatFunc K) E]
    [FiniteDimensional (RatFunc K) E] [IsGalois (RatFunc K) E] :
    (exceptional K E).Finite := by
  classical
  let s := exceptional K E
  let root : s → E := fun i => Classical.choose i.property
  have sq (i : s) : root i * root i = algebraMap (RatFunc K) E (rad i.val) :=
    Classical.choose_spec i.property
  let χ : s → Set (E ≃ₐ[RatFunc K] E) := fun i => {σ | σ (root i) = root i}
  have inj : Function.Injective χ := by
    intro i j h
    apply Subtype.ext
    by_contra ne
    have hχ : ∀ σ : E ≃ₐ[RatFunc K] E, σ (root i) = root i ↔ σ (root j) = root j :=
      fun σ => Set.ext_iff.mp h σ
    obtain ⟨z,hz⟩ := sameCharacter (sq i) (sq j) hχ
    exact distinctLevels ne z hz
  exact Set.finite_coe_iff.mp (Finite.of_injective χ inj)
#print axioms finiteGalois

/-- The rational coordinate can be any nonconstant function of the
upstream curve. Algebraic closure of the constants is not needed.
A finite extension suffices in characteristic zero. -/
theorem finiteExceptional (K E : Type) [Field K] [CharZero K]
    [Field E] [Algebra (RatFunc K) E] [FiniteDimensional (RatFunc K) E] :
    (exceptional K E).Finite := by
  let Ω := AlgebraicClosure (RatFunc K)
  let T := IntermediateField.normalClosure (RatFunc K) E Ω
  let emb : E →ₐ[RatFunc K] T :=
    (normalClosure.algHomEquiv (RatFunc K) E Ω).symm IsAlgClosed.lift
  have : Normal (RatFunc K) T := normalClosure.normal _ _ _
  have : FiniteDimensional (RatFunc K) T := normalClosure.is_finiteDimensional _ _ _
  have : IsGalois (RatFunc K) T := IsGalois.mk
  apply (finiteGalois K T).subset
  rintro c ⟨y,eq⟩
  exact ⟨emb y,by rw [← map_mul, eq, emb.commutes]⟩

#print axioms distinctLevels
#print axioms finiteExceptional

section

open Wedge.Terminal Wedge.Radicals Wedge.LastAxis

variable [CharZero K] {E L : Type} [Field E] [Field L] [Algebra (RatFunc K) E]
    [FiniteDimensional (RatFunc K) E]

omit [CharZero K] [FiniteDimensional (RatFunc K) E] in
/-- A represents the nonconstant squared incident transverse momentum.
E is an upstream function field, embedded in the common field L by φ.
The exceptional set depends on this field over K(A), not on the
choice of a subsequent glass index. -/
theorem glassOutside (φ : E →+* L) (F : Base L)
    (inside : ∀ x, F.mem x → ∃ z : E, φ z = x)
    (a : Stage L)
    (coord : dot a.q a.q = φ (algebraMap (RatFunc K) E RatFunc.X))
    {c : K} (good : c ∉ exceptional K E)
    (glass : a.H*a.H = φ (algebraMap (RatFunc K) E (RatFunc.C c)) - dot a.q a.q) :
    ¬ F.mem a.H := by
  intro hin
  obtain ⟨x,hx⟩ := inside _ hin
  apply good
  refine ⟨x,φ.injective ?_⟩
  rw [map_mul,hx,glass,coord,rad,map_sub,map_sub]

/-- Finitely many squared glass levels can fail. This statement covers
both signs of the selected axial root simultaneously. -/
theorem allButFinite (φ : E →+* L) (F : Base L)
    (inside : ∀ x, F.mem x → ∃ z : E, φ z = x) :
    ∃ bad : Set K, bad.Finite ∧ ∀ c ∉ bad, ∀ a : Stage L,
      dot a.q a.q = φ (algebraMap (RatFunc K) E RatFunc.X) →
      a.H*a.H = φ (algebraMap (RatFunc K) E (RatFunc.C c)) - dot a.q a.q →
      ¬ F.mem a.H := by
  exact ⟨exceptional K E,finiteExceptional K E,
    fun _ good a coord glass => glassOutside φ F inside a coord good glass⟩

/-- A fresh level can also be recognized by having an infinite orbit
under symmetries of the upstream field fixing A. This is a sufficient
test. There is no assumption that these symmetries act on the other
scanner or on the field containing the extra optical radicals. -/
theorem freshLevel {c : K} (E : Type) [Field E] [Algebra (RatFunc K) E]
    [FiniteDimensional (RatFunc K) E] (orbit :
      {d : K | ∃ σ : E ≃+* E, σ (algebraMap (RatFunc K) E (rad c)) =
        algebraMap (RatFunc K) E (rad d)}.Infinite) :
    c ∉ exceptional K E := by
  rintro ⟨y,hy⟩
  apply orbit
  apply (finiteExceptional K E).subset
  rintro d ⟨σ,hσ⟩
  exact ⟨σ y,by rw [← map_mul,hy,hσ]⟩

end

#print axioms allButFinite
#print axioms freshLevel

end Wedge.GlassLevels
