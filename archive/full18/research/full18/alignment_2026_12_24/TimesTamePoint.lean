import TimesTameLocus

/-! Every exceptional time is realized at a point of the regular
graph locus. The isolation radius is uniform over a nonempty open
set of projected scanners. -/
noncomputable section
namespace Wedge.Tame
open Set Filter Topology TopologicalSpace Wedge.AnalyticOptics Wedge.AnalyticOptics.Record
open Wedge.Tenth Wedge.Arbitrary Wedge.Fold Wedge.GlobalReduction
set_option maxHeartbeats 2200000
set_option maxRecDepth 5000
variable {τ : Times} {P : Set Parameters}

theorem bad_point (proof17 : GenericIdentification) (w : RankWitness τ)
    (prior : IsLocallyClosed P) (sub : P ⊆ unrestricted)
    {I : Set ℝ} {t : ℝ} (ti : t ∈ I) (bad : t ∈ failures P τ) :
    ∃ p ∈ locus τ (incidence P τ I), p ∈ carrier (incidence P τ I) t := by
  let E := incidence P τ I
  obtain ⟨U,o,inj,m,n,K,c,s,ne⟩ := patch proof17 w prior sub bad
  let A := interior (Prod.fst '' K)
  have same {a b : Parameters} {z : Parameters} (u : a ∈ U) (v : b ∈ U)
      (ha : a ∈ rivals P τ z) (hb : b ∈ rivals P τ z) : a = b :=
    inj u v (congrArg coord (ha.2.2.2.2.2.symm.trans hb.2.2.2.2.2))
  have one : InjOn Prod.fst K := by
    rintro ⟨x,y⟩ a ⟨z,r⟩ b eq
    change x = z at eq
    subst z
    exact Prod.ext rfl (same (s a).1 (s b).1 (s a).2.2.1 (s b).2.2.1)
  have hit (p : Pair) (hp : p ∈ K) : (p.1,p.2,t) ∈ E :=
    ⟨ti,(s hp).2.2.1,(s hp).2.2.2.1⟩
  obtain ⟨x,hx⟩ := ne
  obtain ⟨p,hp,rfl⟩ := interior_subset hx
  have ca := support c one hit hp hx
  refine ⟨(p.1,p.2,t),⟨hit p hp,(s hp).2.1,?_,carrier_projects ca⟩,ca⟩
  let W : Set Trials := A ×ˢ (U ×ˢ Metric.ball t (radius m))
  have op : IsOpen W := isOpen_interior.prod (o.prod Metric.isOpen_ball)
  refine ⟨W,op,⟨hx,(s hp).1,Metric.mem_ball_self (radial m)⟩,?_⟩
  have uniq (q : Trials) (hq : q ∈ E ∩ W) : (q.1,q.2.1) ∈ K ∧ q.2.2 = t := by
    obtain ⟨z,hz,eq⟩ := interior_subset hq.2.1
    have hz' : (q.1,z.2) ∈ K := by rw [← eq]; exact hz
    have e : q.2.1 = z.2 := same hq.2.2.1 (s hz').1 hq.1.2.1 (s hz').2.2.1
    have mem : (q.1,q.2.1) ∈ K := by rwa [e]
    exact ⟨mem,guard_unique (s mem).2.2.2.2 hq.2.2.2 hq.1.2.2⟩
  rintro q hq r hr eq
  obtain ⟨a,u⟩ := uniq q hq
  obtain ⟨b,v⟩ := uniq r hr
  have e : (q.1,q.2.1) = (r.1,r.2.1) := one a b eq
  exact Prod.ext eq (Prod.ext (congrArg Prod.snd e) (u.trans v.symm))

#print axioms bad_point
end Wedge.Tame
