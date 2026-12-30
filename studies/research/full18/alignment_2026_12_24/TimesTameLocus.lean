import TimesTameBaire

/-! The regular graph locus is defined by the incidence set itself.
Near a point on this locus, projection to the first scanner is injective,
and every neighborhood projects to a set with interior. -/
noncomputable section
namespace Wedge.Tame
open Set Filter Topology TopologicalSpace Wedge.AnalyticOptics Wedge.AnalyticOptics.Record
open Wedge.Tenth Wedge.Arbitrary Wedge.Fold Wedge.GlobalReduction
set_option maxHeartbeats 2200000
set_option maxRecDepth 5000
variable {τ : Times} {P : Set Parameters}

variable {I : Set ℝ} {t : ℝ} {E : Set Trials}

def incidence (P : Set Parameters) (τ : Times) (I : Set ℝ) : Set Trials :=
  {p | p.2.2 ∈ I ∧ p.2.1 ∈ rivals P τ p.1 ∧ p.2.2 ∈ matchAt p.1 p.2.1}

def fiber (E W : Set Trials) (t : ℝ) : Set Parameters :=
  {x | ∃ y, (x,y,t) ∈ E ∩ W}

def carrier (E : Set Trials) (t : ℝ) : Set Trials :=
  {p | ∀ W : Set Trials, IsOpen W → p ∈ W → (interior (fiber E W t)).Nonempty}

def locus (τ : Times) (E : Set Trials) : Set Trials :=
  {p ∈ E | p.2.1 ∈ regular (flattened τ) (domain τ) ∧
    (∃ W : Set Trials, IsOpen W ∧ p ∈ W ∧ InjOn Prod.fst (E ∩ W)) ∧
    ∀ W : Set Trials, IsOpen W → p ∈ W → (interior (Prod.fst '' (E ∩ W))).Nonempty}

theorem carrier_closed (E : Set Trials) (t : ℝ) : IsClosed (carrier E t) := by
  apply isOpen_compl_iff.mp
  apply isOpen_iff_mem_nhds.mpr
  intro p hp
  change ¬ ∀ W : Set Trials, IsOpen W → p ∈ W → (interior (fiber E W t)).Nonempty at hp
  push Not at hp
  obtain ⟨W,o,m,n⟩ := hp
  exact mem_of_superset (o.mem_nhds m) fun _ h k => (k W o h).ne_empty n

theorem carrier_time {p : Trials} (hp : p ∈ carrier E t) : p.2.2 = t := by
  by_contra ne
  let W := {p : Trials | p.2.2 ≠ t}
  have o : IsOpen W := isClosed_singleton.isOpen_compl.preimage
    (continuous_snd.snd : Continuous (fun p : Trials => p.2.2))
  obtain ⟨x,hx⟩ := hp W o ne
  obtain ⟨_,_,h⟩ := interior_subset hx
  exact h rfl

theorem carrier_projects {p : Trials} (hp : p ∈ carrier E t) :
    ∀ W : Set Trials, IsOpen W → p ∈ W → (interior (Prod.fst '' (E ∩ W))).Nonempty := by
  intro W op m
  apply (hp W op m).mono
  apply interior_mono
  rintro x ⟨y,h⟩
  exact ⟨(x,y,t),h,rfl⟩

theorem support {K : Set Pair} (compact : IsCompact K)
    (inj : InjOn Prod.fst K) (cover : ∀ p ∈ K, (p.1,p.2,t) ∈ E)
    {p : Pair} (hp : p ∈ K) (hi : p.1 ∈ interior (Prod.fst '' K)) :
    (p.1,p.2,t) ∈ carrier E t := by
  intro W op m
  let B := {z : Pair | (z.1,z.2,t) ∈ W}
  have b : IsOpen B := op.preimage
    (continuous_fst.prodMk (continuous_snd.prodMk continuous_const))
  let C := Prod.fst '' (K \ B)
  have closed : IsClosed C := ((compact.diff b).image continuous_fst).isClosed
  have free : p.1 ∈ Cᶜ := by
    rintro ⟨q,⟨hq,bad⟩,eq⟩
    have e := inj hq hp eq
    exact bad (e.symm ▸ (show p ∈ B from m))
  have sub : interior (Prod.fst '' K) ∩ Cᶜ ⊆ fiber E W t := by
    rintro x ⟨i,k⟩
    obtain ⟨q,hq,rfl⟩ := interior_subset i
    exact ⟨q.2,cover q hq,Classical.byContradiction fun n => k ⟨q,⟨hq,n⟩,rfl⟩⟩
  exact ⟨p.1,interior_maximal sub (isOpen_interior.inter closed.isOpen_compl) ⟨hi,free⟩⟩

#print axioms carrier_closed
#print axioms carrier_time
#print axioms carrier_projects
#print axioms support
end Wedge.Tame
