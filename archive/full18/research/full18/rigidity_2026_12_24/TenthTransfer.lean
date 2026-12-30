import TenthReference

/-! Quantifier order and the actual nine-position theorem on the strict
seventeen-exposure chart. The shorter proof uses no auxiliary complex
root selections. It does not assume transmission between exposures. -/
noncomputable section
open Set
namespace Wedge.Tenth
open Wedge.AnalyticOptics Wedge.AnalyticOptics.Record Wedge.Sampling
open Wedge.GlobalReduction Wedge.Specialization Wedge.Candidates
set_option maxHeartbeats 1500000

theorem countableUniform {P : Set Parameters} {s : ℝ} (hs : 0 < s)
    (strict : P ⊆ allowedAt s) (window : ∀ x ∈ P, windowAt s x) :
    IsMeagre {x | ¬ (rivals P (clock s 9) x).Countable} := by
  obtain ⟨G,op,_,dense,fin⟩ := generic_finite_candidates s hs
  apply (edge op).mono
  intro x large
  have h : x ∈ P := by
    by_contra h
    apply large
    apply (Set.countable_empty).mono
    exact fun y hy => (h hy.1).elim
  refine ⟨dense (strict h),?_⟩
  intro hx
  apply large
  apply (fin x hx 9 le_rfl).countable.mono
  rintro y ⟨_,hy,_,_,_,same⟩
  have a := strict hy
  exact ⟨a.1,fun i => (a.2 i).le,window y hy,same⟩

/-- The instrument prior at the nine readings can be narrower than
the one used for the auxiliary grids. In particular, the former may
require strict transmission at all seventeen original ticks. -/
theorem transferGrid (proof17 : GenericIdentification)
    {P Q : Set Parameters} (sub : P ⊆ Q) (phases : independentPhases Q)
    {q : ℚ} {n : ℕ} {pos : 0 < (n : ℝ)} (guide : ClockPrior Q n pos) :
    IsMeagre (gridExceptions P q n) := by
  apply (shiftedGrid phases q n (referenceGrid proof17 guide)).mono
  rintro x ⟨hx,dx,y,hy,dy,d,e⟩
  exact ⟨sub hx,dx,y,sub hy,dy,d,e⟩

/-- For the uniform initial nine readings, a fixed tenth time can be
selected anywhere in an open interval. The comparison prior here
is restricted to the existing strict seventeen-tick chart. -/
theorem uniformDesign (proof17 : GenericIdentification)
    {P Q : Set Parameters} (prior : IsLocallyClosed P) (sub : P ⊆ Q)
    (phases : independentPhases Q) {s : ℝ} (hs : 0 < s)
    (strict : P ⊆ allowedAt s) (window : ∀ x ∈ P, windowAt s x)
    (S : ℝ) (guide : ∀ n : ℕ, ∀ pos : 0 < (n : ℝ), S < n → ClockPrior Q n pos)
    {a b : ℝ} (ab : a < b) :
    ∃ t ∈ Ioo a b, IsMeagre (exceptions P (clock s 9) t) :=
  chooseTenth prior (tenthGeneric prior (clock s 9) (countableUniform hs strict window) S
    (fun _ n pos sn => transferGrid proof17 sub phases (guide n pos sn))) ab

/-- The finite exceptional set for any first-nine schedule satisfying
the generic countability premise. Its times precede the choice of the
unknown generating scanner. -/
theorem finiteDesign (proof17 : GenericIdentification)
    {P Q : Set Parameters} (prior : IsLocallyClosed P) (sub : P ⊆ Q)
    (phases : independentPhases Q) (τ : Fin 9 → ℝ)
    (nine : IsMeagre {x | ¬ (rivals P τ x).Countable})
    (S : ℝ) (guide : ∀ n : ℕ, ∀ pos : 0 < (n : ℝ), S < n → ClockPrior Q n pos)
    (I : Set ℝ) (tame : (I ∩ failures P τ).Infinite → (interior (I ∩ failures P τ)).Nonempty) :
    ∃ T : Set ℝ, T.Finite ∧ T ⊆ I ∧ ∀ t ∈ I, t ∉ T →
      ∃ E : Set Parameters, IsMeagre E ∧
        ∀ x ∈ P, x ∉ E → x ∈ domain τ → valid x t →
        ∀ y ∈ P, y ∈ domain τ → valid y t →
        trace τ x = trace τ y → posn x t = posn y t → x = y :=
  tenthUpper prior τ nine S
    (fun _ n pos sn => transferGrid proof17 sub phases (guide n pos sn)) I tame

#print axioms countableUniform
#print axioms transferGrid
#print axioms uniformDesign
#print axioms finiteDesign
end Wedge.Tenth
