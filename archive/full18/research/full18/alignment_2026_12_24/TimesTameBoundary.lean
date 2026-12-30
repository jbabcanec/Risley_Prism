import TimesTameCompact

/-! Every accumulation time must be realized as the time coordinate
of a limiting pair with a singular rival or a failed domain condition.
The exceptional set is finite away from such limits. -/
noncomputable section
namespace Wedge.Tame
open Set Filter Topology TopologicalSpace Wedge.AnalyticOptics Wedge.AnalyticOptics.Record
open Wedge.Tenth Wedge.Arbitrary Wedge.Fold Wedge.GlobalReduction
set_option maxHeartbeats 2200000
set_option maxRecDepth 5000
variable {τ : Times} {P : Set Parameters}


variable {I : Set ℝ}

def boundaryPairs (P : Set Parameters) (τ : Times) (I : Set ℝ) : Set Trials :=
  {p ∈ closure (supported P τ I) | ¬ safe τ p}

theorem accumulation (proof17 : GenericIdentification) (w : RankWitness τ)
    (prior : IsLocallyClosed P) (sub : P ⊆ unrestricted)
    (bP : Bornology.IsBounded P) (bI : Bornology.IsBounded I)
    {t : ℝ} (a : AccPt t (𝓟 (I ∩ failures P τ))) :
    ∃ p ∈ boundaryPairs P τ I, p.2.2 = t := by
  let S := {p ∈ supported P τ I | p.2.2 ≠ t}
  have h : closure S ⊆ closure (supported P τ I) := closure_mono fun _ m => m.1
  have c := (compact_support τ bP.isCompact_closure bI.isCompact_closure).of_isClosed_subset
    isClosed_closure h
  let label := fun p : Trials => p.2.2
  have closed : IsClosed (label '' closure S) := (c.image continuous_snd.snd).isClosed
  have have_label : (I ∩ failures P τ) \ {t} ⊆ label '' closure S := by
    rintro s ⟨m,n⟩
    obtain ⟨q,k,e⟩ := supported_time proof17 w prior sub m
    exact ⟨q,subset_closure ⟨k,fun r => n (e.symm.trans r)⟩,e⟩
  have ht := mem_closure_iff_clusterPt.mpr (accPt_principal_iff_clusterPt.mp a)
  obtain ⟨p,m,e⟩ := closure_minimal have_label closed ht
  refine ⟨p,⟨h m,?_⟩,e⟩
  intro g
  obtain ⟨Z,o,n,z⟩ := local_label (I:=I) proof17 w sub g
  obtain ⟨q,k,u,v⟩ := mem_closure_iff.mp m Z o n
  exact v ((z _ q ⟨k,u.1.1⟩ u.2).trans e)

theorem bounded_obstruction (proof17 : GenericIdentification) (w : RankWitness τ)
    (prior : IsLocallyClosed P) (sub : P ⊆ unrestricted)
    (bP : Bornology.IsBounded P) (bI : Bornology.IsBounded I)
    (large : (I ∩ failures P τ).Infinite) :
    (boundaryPairs P τ I).Nonempty := by
  by_contra none
  apply large
  apply finite_compact proof17 w prior sub
    (compact_support τ bP.isCompact_closure bI.isCompact_closure) subset_closure
  intro p hp
  exact Classical.byContradiction fun n => none ⟨p,hp,n⟩

theorem bounded_design (proof17 : GenericIdentification) (w : RankWitness τ)
    (prior : IsLocallyClosed P) (sub : P ⊆ unrestricted)
    (bP : Bornology.IsBounded P) (bI : Bornology.IsBounded I)
    (empty : boundaryPairs P τ I = ∅) : Design P τ I :=
  design_of_finite prior (Classical.byContradiction fun h =>
    (bounded_obstruction proof17 w prior sub bP bI h).ne_empty empty)

#print axioms accumulation
#print axioms bounded_obstruction
#print axioms bounded_design
end Wedge.Tame
