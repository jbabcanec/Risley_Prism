import TimesTameDesign
import TimesTameIsolation

/-! Restrict attention to those pairs whose label survives in every
neighborhood. Finite design follows whenever these pairs have compact
closure inside the open region of strict rays and regular rivals. -/
noncomputable section
namespace Wedge.Tame
open Set Filter Topology TopologicalSpace Wedge.AnalyticOptics Wedge.AnalyticOptics.Record
open Wedge.Tenth Wedge.Arbitrary Wedge.Fold Wedge.GlobalReduction
set_option maxHeartbeats 2200000
set_option maxRecDepth 5000
variable {τ : Times} {P : Set Parameters}


variable {I : Set ℝ}

def supported (P : Set Parameters) (τ : Times) (I : Set ℝ) : Set Trials :=
  {p ∈ locus τ (incidence P τ I) | p ∈ carrier (incidence P τ I) p.2.2}

theorem supported_time (proof17 : GenericIdentification) (w : RankWitness τ)
    (prior : IsLocallyClosed P) (sub : P ⊆ unrestricted) {s : ℝ}
    (h : s ∈ I ∩ failures P τ) :
    ∃ p ∈ supported P τ I, p.2.2 = s := by
  obtain ⟨p,l,c⟩ := bad_point proof17 w prior sub h.1 h.2
  have eq := carrier_time c
  exact ⟨p,⟨l,by rw [eq]; exact c⟩,eq⟩

theorem compact_support (τ : Times) (cP : IsCompact (closure P))
    (cI : IsCompact (closure I)) : IsCompact (closure (supported P τ I)) := by
  have c := cP.prod (cP.prod cI)
  refine c.of_isClosed_subset isClosed_closure (closure_minimal ?_ c.isClosed)
  intro p hp
  have e := hp.1.1
  exact ⟨subset_closure e.2.1.1,subset_closure e.2.1.2.1,subset_closure e.1⟩

theorem finite_compact (proof17 : GenericIdentification) (w : RankWitness τ)
    (prior : IsLocallyClosed P) (sub : P ⊆ unrestricted)
    {K : Set Trials} (c : IsCompact K) (cover : supported P τ I ⊆ K)
    (guard : ∀ p ∈ K, safe τ p) : (I ∩ failures P τ).Finite := by
  classical
  have near (p : Trials) :
      ∃ Z : Set Trials, IsOpen Z ∧ p ∈ Z ∧
        (p ∈ K → ∀ q ∈ Z ∩ supported P τ I, q.2.2 = p.2.2) := by
    by_cases h : p ∈ K
    · obtain ⟨Z,o,m,a⟩ := local_label (I:=I) proof17 w sub (guard p h)
      exact ⟨Z,o,m,fun _ q k => a _ q ⟨k.1,k.2.1.1⟩ k.2.2⟩
    exact ⟨univ,isOpen_univ,mem_univ _,fun hm => (h hm).elim⟩
  choose Z hz using near
  obtain ⟨F,inside,all⟩ := c.elim_nhds_subcover Z fun p _ => (hz p).1.mem_nhds (hz p).2.1
  apply (F.finite_toSet.image (fun p : Trials => p.2.2)).subset
  intro s h
  obtain ⟨q,m,e⟩ := supported_time proof17 w prior sub h
  obtain ⟨p,pf,k⟩ := mem_iUnion₂.mp (all (cover m))
  exact ⟨p,pf,((hz p).2.2 (inside p pf) q ⟨k,m⟩).symm.trans e⟩

theorem design_of_regular_closure (proof17 : GenericIdentification) (w : RankWitness τ)
    (prior : IsLocallyClosed P) (sub : P ⊆ unrestricted)
    (cP : IsCompact (closure P)) (cI : IsCompact (closure I))
    (guard : ∀ p ∈ closure (supported P τ I), safe τ p) : Design P τ I :=
  design_of_finite prior (finite_compact proof17 w prior sub
    (compact_support τ cP cI) subset_closure guard)

#print axioms supported_time
#print axioms compact_support
#print axioms finite_compact
#print axioms design_of_regular_closure
end Wedge.Tame
