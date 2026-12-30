import TimesDerivative
import TimesWitness
import ArbitraryNine

/-! The witness schedules form an open dense set in all nine-tuples
of real times. Projection is open. Density uses a common flat scanner
to lift every neighborhood in time to the joint chart. -/
noncomputable section
namespace Wedge.Arbitrary
open Set Wedge.AnalyticOptics Wedge.AnalyticOptics.Record Wedge.Fold
set_option maxHeartbeats 1900000
set_option maxRecDepth 4000

theorem generic_schedules : IsOpen {τ : Times | RankWitness τ} ∧
    Dense {τ : Times | RankWitness τ} := by
  obtain ⟨x,hx,r⟩ := rank_clock
  have h : (clock20 9,x) ∈ jointDomain := hx
  let G := {p ∈ jointDomain | Function.Injective (partialJac p).mulVec}
  obtain ⟨op,dense⟩ : IsOpen G ∧ jointDomain ⊆ closure G :=
    Persistence.generic_rank joint_open joint_connected partialJac partial_analytic
      ⟨_,h,(partial_regular h).mpr r⟩
  have eq : {τ : Times | RankWitness τ} = Prod.fst '' G := by
    ext τ
    constructor
    · rintro ⟨z,hz,i⟩
      have a : (τ,z) ∈ jointDomain := hz
      exact ⟨(τ,z),⟨a,(partial_regular a).mpr i⟩,rfl⟩
    · rintro ⟨⟨σ,z⟩,⟨hz,i⟩,rfl⟩
      exact ⟨z,hz,(partial_regular hz).mp i⟩
  rw [eq]
  refine ⟨isOpenMap_fst _ op,?_⟩
  intro τ
  obtain ⟨z,hz⟩ := flat_center
  have mem : (τ,z) ∈ closure G := dense (hz τ)
  apply mem_closure_iff.mpr
  intro U o u
  obtain ⟨p,m,g⟩ := mem_closure_iff.mp mem _ (o.preimage continuous_fst) u
  exact ⟨p.1,m,p,g,rfl⟩

theorem generic_nine :
    ∃ A : Set Times, IsOpen A ∧ Dense A ∧ ∀ τ ∈ A,
      (∃ G : Set Parameters, IsOpen G ∧ G ⊆ openNine τ ∧ openNine τ ⊆ closure G ∧
        ∀ x ∈ G, ∃ U : Set Parameters, IsOpen U ∧ x ∈ U ∧ U ⊆ domain τ ∧
          InjOn (trace τ) U) ∧
      IsMeagre {x ∈ openNine τ | ¬ {y ∈ domain τ | trace τ y = trace τ x}.Countable} :=
  ⟨_,generic_schedules.1,generic_schedules.2,fun _ w => ⟨local_nine w,countable_nine w⟩⟩

#print axioms generic_schedules
#print axioms generic_nine
end Wedge.Arbitrary
