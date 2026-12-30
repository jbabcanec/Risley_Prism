import ArbitraryNine

/-! Tenth exposure after any nine times admitting one full-rank
scanner. A verified open fold for that schedule supplies such a point. -/
noncomputable section
namespace Wedge.Arbitrary
open Set Wedge.AnalyticOptics Wedge.AnalyticOptics.Record
open Wedge.Fold Wedge.Specialization Wedge.Tenth Wedge.GlobalReduction
set_option maxHeartbeats 2000000

variable {τ : Fin 9 → ℝ} {P : Set Parameters} {s : ℝ}

theorem choose_tenth (proof17 : GenericIdentification)
    (prior : IsLocallyClosed P) (phases : independentPhases P)
    (bounds : Bounds P s) (w : RankWitness τ) {u v : ℝ} (uv : u < v) :
    ∃ t ∈ Ioo u v, IsMeagre (exceptions P τ t) :=
  designedTime prior phases τ (countable_rivals w bounds.glass) s
    (fun n pos sn => referenceGrid proof17 (gridGuide bounds n pos sn)) uv

theorem choose_after_multiple (proof17 : GenericIdentification)
    (prior : IsLocallyClosed P) (phases : independentPhases P)
    (bounds : Bounds P s) (h : Multiple τ P) {u v : ℝ} (uv : u < v) :
    ∃ t ∈ Ioo u v, IsMeagre (exceptions P τ t) :=
  choose_tenth proof17 prior phases bounds (rank_of_multiple bounds.glass h) uv

theorem except_finitely_many (proof17 : GenericIdentification)
    (prior : IsLocallyClosed P) (phases : independentPhases P)
    (bounds : Bounds P s) (w : RankWitness τ) (I : Set ℝ)
    (tame : (I ∩ failures P τ).Infinite → (interior (I ∩ failures P τ)).Nonempty) :
    ∃ T : Set ℝ, T.Finite ∧ T ⊆ I ∧ ∀ t ∈ I, t ∉ T →
      ∃ E : Set Parameters, IsMeagre E ∧
        ∀ x ∈ P, x ∉ E → x ∈ domain τ → valid x t →
        ∀ y ∈ P, y ∈ domain τ → valid y t →
        trace τ x = trace τ y → posn x t = posn y t → x = y :=
  finiteDesign proof17 prior (fun _ h => h) phases τ (countable_rivals w bounds.glass)
    s (gridGuide bounds) I tame

#print axioms choose_tenth
#print axioms choose_after_multiple
#print axioms except_finitely_many
end Wedge.Arbitrary
