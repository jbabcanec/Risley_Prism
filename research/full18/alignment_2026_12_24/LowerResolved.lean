import PhysicalFoldMatch
import PhysicalFoldBeam
import LowerSchedules
import VerifiedSeries
import CoeffJets

/-! The two certified singular points persist for every schedule
of nine distinct real times. No restriction on signs, spacing or
regularity of the schedule is required for the lower bound. -/
noncomputable section
namespace Wedge.Fold.Physical
open Wedge.Arbitrary Wedge.GlobalReduction
set_option maxHeartbeats 1800000
set_option maxRecDepth 6000

theorem resolved_expansion (t : ℝ) (ht : t*t = (disc:ℝ)) :
    OneExpansion t :=
  of_prediction (prediction_series t) (coeff_first t ht) (coeff_second t ht)

/-- The open ambiguity occurs inside an ordered, strict subprior
with all speeds positive and below any given positive cap. -/
theorem resolved_nine {B : ℝ} (hB : 0 < B) (τ : Fin 9 → ℝ) (d : Function.Injective τ) :
    RegularMultiple τ (prior B) := by
  obtain ⟨t,_,ht,_⟩ := two_roots
  exact all_nine ht (resolved_expansion t ht) hB τ d

/-- The two regular explanations may be separated by the first
transverse component of the incident beam direction. -/
theorem resolved_beams {B : ℝ} (hB : 0 < B) (τ : Fin 9 → ℝ) (d : Function.Injective τ) :
    SplitBeams τ B (fun x => Function.Injective
      (fderiv ℝ (Wedge.AnalyticOptics.Record.trace τ) x)) := by
  obtain ⟨t,_,ht,_⟩ := two_roots
  exact regular_beams (split_beams d hB ht (expansion_all (resolved_expansion t ht) τ))

/-- Even schedules with repeated times have an open set of ambiguous
input scanners if there are at most nine observations. -/
theorem resolved_lower {m : ℕ} (τ : Fin m → ℝ) (hm : m ≤ 9) {B : ℝ} (hB : 0 < B) :
    OpenAmbiguity τ B := by
  obtain ⟨σ,d,sub⟩ := complete_schedule τ hm
  exact under_projection (resolved_nine hB σ d) sub

theorem resolved_rank (τ : Fin 9 → ℝ) (d : Function.Injective τ) : RankWitness τ := by
  obtain ⟨t,_,ht,_⟩ := two_roots
  exact rank_nine ht (resolved_expansion t ht) d

theorem resolved_ten (proof17 : GenericIdentification) (τ : Fin 9 → ℝ)
    (d : Function.Injective τ) : TenIdentifies τ :=
  unbounded proof17 (resolved_rank τ d)

#print axioms resolved_expansion
#print axioms resolved_nine
#print axioms resolved_beams
#print axioms resolved_lower
#print axioms resolved_rank
#print axioms resolved_ten
end Wedge.Fold.Physical
