import TimesTamePropagation
import TimesTamePoint
import TimesTamePieces

/-! A component theorem on the regular incidence graph suffices for
one finite set of exceptional times. This formulation does not assume
a finiteness property of the set of bad times itself. -/
noncomputable section
namespace Wedge.Tame
open Set Filter Topology TopologicalSpace Wedge.AnalyticOptics Wedge.AnalyticOptics.Record
open Wedge.Tenth Wedge.Arbitrary Wedge.Fold Wedge.GlobalReduction
set_option maxHeartbeats 2200000
set_option maxRecDepth 5000
variable {τ : Times} {P : Set Parameters}

variable {I : Set ℝ}

theorem finite_pieces (proof17 : GenericIdentification) (w : RankWitness τ)
    (prior : IsLocallyClosed P) (sub : P ⊆ unrestricted)
    (components : FinitePieces (locus τ (incidence P τ I))) :
    (I ∩ failures P τ).Finite :=
  labels components (carrier_closed (incidence P τ I))
    (fun _ _ l c => carrier_open l c)
    (fun _ _ h => carrier_time h)
    (fun _ h => bad_point proof17 w prior sub h.1 h.2)

def Design (P : Set Parameters) (τ : Times) (I : Set ℝ) : Prop :=
  ∃ T : Set ℝ, T.Finite ∧ T ⊆ I ∧ ∀ t ∈ I, t ∉ T →
    ∃ E : Set Parameters, IsMeagre E ∧
      ∀ x ∈ P, x ∉ E → x ∈ domain τ → valid x t →
      ∀ y ∈ P, y ∈ domain τ → valid y t →
      trace τ x = trace τ y → posn x t = posn y t → x = y

theorem design_of_finite (prior : IsLocallyClosed P)
    (fin : (I ∩ failures P τ).Finite) : Design P τ I := by
  refine ⟨_,fin,inter_subset_left,?_⟩
  intro t ti good
  have h : t ∉ failures P τ := fun m => good ⟨ti,m⟩
  rw [failures_eq prior] at h
  have small : IsMeagre (exceptions P τ t) := Classical.byContradiction h
  refine ⟨_,small,?_⟩
  intro x hx ok dx vx y hy dy vy e v
  by_contra ne
  exact ok ⟨y,⟨hx,hy,ne,dx,dy,e⟩,vx,vy,v⟩

theorem design_of_components (proof17 : GenericIdentification) (w : RankWitness τ)
    (prior : IsLocallyClosed P) (sub : P ⊆ unrestricted)
    (components : FinitePieces (locus τ (incidence P τ I))) : Design P τ I :=
  design_of_finite prior (finite_pieces proof17 w prior sub components)

#print axioms finite_pieces
#print axioms design_of_finite
#print axioms design_of_components
end Wedge.Tame
