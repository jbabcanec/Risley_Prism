import TimesTameDesign

/-! At each exceptional time there is a relatively open patch of the
raw incidence set on which the time coordinate is constant. -/
noncomputable section
namespace Wedge.Tame
open Set Filter Topology TopologicalSpace Wedge.AnalyticOptics Wedge.AnalyticOptics.Record
open Wedge.Tenth Wedge.Arbitrary Wedge.Fold Wedge.GlobalReduction
set_option maxHeartbeats 2200000
set_option maxRecDepth 5000
variable {τ : Times} {P : Set Parameters}


def localValues (E : Set Trials) : Set ℝ :=
  {t | ∃ W : Set Trials, IsOpen W ∧ (W ∩ E).Nonempty ∧ ∀ q ∈ W ∩ E, q.2.2 = t}

theorem bad_constant (proof17 : GenericIdentification) (w : RankWitness τ)
    (prior : IsLocallyClosed P) (sub : P ⊆ unrestricted) (I : Set ℝ) :
    I ∩ failures P τ ⊆ localValues (incidence P τ I) := by
  rintro t ⟨ti,bad⟩
  obtain ⟨U,o,inj,m,n,K,_,s,x,hx⟩ := patch proof17 w prior sub bad
  let W := interior (Prod.fst '' K) ×ˢ (U ×ˢ Metric.ball t (radius m))
  have op : IsOpen W := isOpen_interior.prod (o.prod Metric.isOpen_ball)
  refine ⟨W,op,?_,?_⟩
  · obtain ⟨p,hp,rfl⟩ := interior_subset hx
    exact ⟨(p.1,p.2,t),⟨hx,(s hp).1,Metric.mem_ball_self (radial m)⟩,
      ti,(s hp).2.2.1,(s hp).2.2.2.1⟩
  rintro q ⟨b,e⟩
  obtain ⟨z,hz,eq⟩ := interior_subset b.1
  have hz' : (q.1,z.2) ∈ K := by rw [← eq]; exact hz
  have idy : q.2.1 = z.2 := inj b.2.1 (s hz').1 (congrArg coord
    (e.2.1.2.2.2.2.2.symm.trans (s hz').2.2.1.2.2.2.2.2))
  have mem : (q.1,q.2.1) ∈ K := by rwa [idy]
  exact guard_unique (s mem).2.2.2.2 b.2.2 e.2.2

theorem finite_local (proof17 : GenericIdentification) (w : RankWitness τ)
    (prior : IsLocallyClosed P) (sub : P ⊆ unrestricted) {I : Set ℝ}
    {C : Set (Set Trials)} (fin : C.Finite) (inside : ∀ Z ∈ C, Z ⊆ incidence P τ I)
    (dense : incidence P τ I ⊆ closure (⋃₀ C))
    (const : ∀ Z ∈ C, (localValues Z).Subsingleton) : (I ∩ failures P τ).Finite := by
  apply (fin.biUnion (fun Z h => (const Z h).finite)).subset
  intro t ht
  obtain ⟨W,o,⟨p,m,e⟩,same⟩ := bad_constant proof17 w prior sub I ht
  obtain ⟨q,n,d⟩ := mem_closure_iff.mp (dense e) W o m
  obtain ⟨Z,z,k⟩ := mem_sUnion.mp d
  exact mem_iUnion₂.mpr ⟨Z,z,W,o,⟨q,n,k⟩,fun r b => same r ⟨b.1,inside Z z b.2⟩⟩

#print axioms bad_constant
#print axioms finite_local
end Wedge.Tame
