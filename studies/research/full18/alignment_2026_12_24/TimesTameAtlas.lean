import TimesTameConstant

/-! A finite family of parametrized pieces dense in the coincidence
set suffices. Only the time coordinate needs to be analytic. -/
noncomputable section
namespace Wedge.Tame
open Set Filter Topology TopologicalSpace Wedge.AnalyticOptics Wedge.AnalyticOptics.Record
open Wedge.Tenth Wedge.Arbitrary Wedge.Fold Wedge.GlobalReduction
set_option maxHeartbeats 2200000
set_option maxRecDepth 5000
variable {τ : Times} {P : Set Parameters}


def piece (Z : Set Trials) : Prop :=
  ∃ n : ℕ, ∃ U : Set (Fin n → ℝ), ∃ f : (Fin n → ℝ) → Trials,
    IsOpen U ∧ IsPreconnected U ∧ ContinuousOn f U ∧
      AnalyticOnNhd ℝ (fun x => (f x).2.2) U ∧ Z = f '' U

def Parametrized (E : Set Trials) : Prop :=
  ∃ C : Set (Set Trials), C.Finite ∧ (∀ Z ∈ C, Z ⊆ E) ∧
    E ⊆ closure (⋃₀ C) ∧ ∀ Z ∈ C, piece Z

theorem time_on_piece {Z : Set Trials} (h : piece Z) {t : ℝ}
    (val : t ∈ localValues Z) : ∀ p ∈ Z, p.2.2 = t := by
  obtain ⟨n,U,f,o,c,s,a,rfl⟩ := h
  obtain ⟨W,op,⟨_,m,x,hx,rfl⟩,same⟩ := val
  have near : (fun u => (f u).2.2) =ᶠ[𝓝 x] (fun _ => t) := by
    filter_upwards [o.mem_nhds hx,(s.continuousAt (o.mem_nhds hx)).eventually
      (op.mem_nhds m)] with u hu k
    exact same (f u) ⟨k,u,hu,rfl⟩
  have b : AnalyticOnNhd ℝ (fun _ : Fin n → ℝ => t) U := fun _ _ => analyticAt_const
  have eq := a.eqOn_of_preconnected_of_eventuallyEq b c hx near
  rintro p ⟨u,hu,rfl⟩
  exact eq hu

theorem finite_parametrized (proof17 : GenericIdentification) (w : RankWitness τ)
    (prior : IsLocallyClosed P) (sub : P ⊆ unrestricted) {I : Set ℝ}
    (charts : Parametrized (incidence P τ I)) : (I ∩ failures P τ).Finite := by
  obtain ⟨C,fin,inside,dense,each⟩ := charts
  apply finite_local proof17 w prior sub fin inside dense
  intro Z z s hs t ht
  have point := hs
  obtain ⟨_,_,⟨p,_,k⟩,_⟩ := point
  exact (time_on_piece (each Z z) hs p k).symm.trans (time_on_piece (each Z z) ht p k)

theorem design_of_parametrization (proof17 : GenericIdentification) (w : RankWitness τ)
    (prior : IsLocallyClosed P) (sub : P ⊆ unrestricted) {I : Set ℝ}
    (charts : Parametrized (incidence P τ I)) : Design P τ I :=
  design_of_finite prior (finite_parametrized proof17 w prior sub charts)

#print axioms time_on_piece
#print axioms finite_parametrized
#print axioms design_of_parametrization
end Wedge.Tame
