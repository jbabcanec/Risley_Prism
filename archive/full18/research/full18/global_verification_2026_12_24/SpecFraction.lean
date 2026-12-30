import Mathlib.FieldTheory.IntermediateField.Adjoin.Basic
import Mathlib.Algebra.MvPolynomial.CommRing
import Mathlib.Analysis.Complex.Basic
import Mathlib.Analysis.Analytic.Uniqueness
import Mathlib.Analysis.Analytic.Constructions
import Mathlib.Tactic.DeriveFintype
import Mathlib.Tactic.Ring

/-!
Specializing descended coordinates. Work over the complex numbers so that an
identity proved on the algebraic graph can be used without a real-coefficient
descent. A single polynomial in the outputs controls all the coordinates.
-/
noncomputable section
namespace Wedge.Specialization
open Filter Topology MvPolynomial

variable {E K I J : Type} [NormedAddCommGroup E] [NormedSpace ℝ E]
  [Field K] [Algebra ℂ K] {U : Set E}

def restrict (U : Set E) (f : E → ℂ) : U → ℂ := fun x => f x.val

/-- Faithfulness is required only on analytic functions. A homomorphism
on the whole product may have a kernel on other functions. -/
def Faithful (ψ : (U → ℂ) →ₐ[ℂ] K) : Prop :=
  ∀ f : E → ℂ, AnalyticOnNhd ℝ f U → ψ (restrict U f) = 0 → ∀ x ∈ U, f x = 0

def image (ψ : (U → ℂ) →ₐ[ℂ] K) (y : E → I → ℂ) (j : I) :=
  ψ (restrict U (fun x => y x j))

def observed (ψ : (U → ℂ) →ₐ[ℂ] K) (y : E → I → ℂ) : IntermediateField ℂ K :=
  IntermediateField.adjoin ℂ (Set.range (image ψ y))

def atRecord (y : E → I → ℂ) (p : MvPolynomial I ℂ) (x : E) := eval (y x) p

theorem analytic_eval {y : E → I → ℂ}
    (hy : ∀ j, AnalyticOnNhd ℝ (fun x => y x j) U) (p : MvPolynomial I ℂ) :
    AnalyticOnNhd ℝ (atRecord y p) U := by
  unfold atRecord
  apply MvPolynomial.induction_on p
  · intro a
    simp only [eval_C]
    exact analyticOnNhd_const
  · intro a b ha hb
    simp only [map_add]
    exact ha.add hb
  · intro a i ha
    simp only [map_mul, eval_X]
    exact ha.mul (hy i)

omit [NormedSpace ℝ E] in
theorem continuous_eval {y : E → I → ℂ} {b : E}
    (hy : ∀ j, ContinuousWithinAt (fun x => y x j) U b) (p : MvPolynomial I ℂ) :
    ContinuousWithinAt (atRecord y p) U b := by
  unfold atRecord
  apply MvPolynomial.induction_on p
  · intro a
    simp only [eval_C]
    exact continuousWithinAt_const
  · intro a c ha hc
    simp only [map_add]
    exact ha.add hc
  · intro a i ha
    simp only [map_mul, eval_X]
    exact ha.mul (hy i)

omit [NormedAddCommGroup E] [NormedSpace ℝ E] in
theorem image_eval (ψ : (U → ℂ) →ₐ[ℂ] K) (y : E → I → ℂ)
    (p : MvPolynomial I ℂ) :
    ψ (restrict U (atRecord y p)) = aeval (image ψ y) p := by
  apply MvPolynomial.induction_on p
  · intro a
    rw [aeval_C, ← ψ.commutes]
    apply congrArg ψ
    ext1 x
    exact eval_C a
  · intro a c ha hc
    rw [map_add, ← ha, ← hc, ← map_add]
    apply congrArg ψ
    ext1 x
    exact map_add _ _ _
  · intro a i ha
    rw [map_mul, aeval_X, ← ha]
    unfold image
    rw [← map_mul]
    apply congrArg ψ
    ext1 x
    exact (map_mul _ _ _).trans (congrArg (eval (y x.val) a * ·) (eval_X i))

/-- A rational element can have denominator zero in a naïve presentation
because inversion is total. Normalize that case to 0/1 before multiplying. -/
theorem present {z : K} {v : I → K}
    (hz : z ∈ IntermediateField.adjoin ℂ (Set.range v)) :
    ∃ p q : MvPolynomial I ℂ, aeval v q ≠ 0 ∧ aeval v p = aeval v q * z := by
  classical
  obtain ⟨a,b,e⟩ := (IntermediateField.mem_adjoin_iff ℂ z).mp hz
  let lift : Set.range v → I := fun j => Classical.choose j.property
  have vl : v ∘ lift = (Subtype.val : Set.range v → K) := by
    funext j
    exact Classical.choose_spec j.property
  have eq : z = aeval v (rename lift a) / aeval v (rename lift b) := by
    rw [aeval_rename,aeval_rename,vl,e]
  by_cases h : aeval v (rename lift b) = 0
  · refine ⟨0,1,by simp,?_⟩
    simp [eq,h]
  · exact ⟨rename lift a,rename lift b,h,
      by rw [eq,mul_div_cancel₀ _ h]⟩

/-- One output denominator for a finite family of rational readouts. -/
theorem common [Fintype J] {v : I → K} {w : J → K}
    (hw : ∀ j, w j ∈ IntermediateField.adjoin ℂ (Set.range v)) :
    ∃ (p : J → MvPolynomial I ℂ) (q : MvPolynomial I ℂ), aeval v q ≠ 0 ∧
      ∀ j, aeval v (p j) = aeval v q * w j := by
  classical
  choose a b nz eq using fun j => present (hw j)
  let c (j) := ∏ i ∈ Finset.univ.erase j, b i
  refine ⟨fun j => c j * a j, ∏ j, b j, ?_, ?_⟩
  · rw [map_prod]
    exact Finset.prod_ne_zero_iff.mpr fun j _ => nz j
  · intro j
    have fact : c j * b j = ∏ i, b i := Finset.prod_erase_mul _ b (Finset.mem_univ j)
    rw [map_mul,eq,← mul_assoc,← map_mul,fact]

#print axioms present
#print axioms common

end Wedge.Specialization
end
