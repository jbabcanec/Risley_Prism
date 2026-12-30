import SignsCharts
import SignsTime
import SignsTransfer

/-! Local constancy of time on a bounded optical formula admits only
finitely many values once zero sets satisfy the local isolation lemma.
The compact cover is taken on the closure, so limit points may violate
the strict transmission inequalities. -/

noncomputable section
namespace Wedge.Local
open Set Filter Topology Wedge.Formula Wedge.Formula.Signs Wedge.Tame
open Wedge.Tenth Wedge.AnalyticOptics Wedge.AnalyticOptics.Record
set_option maxHeartbeats 2200000
set_option maxRecDepth 4000

variable {E : Set Trials}

def isolatedTime (E : Set Trials) (x : Trials) : Prop :=
  x ∈ E ∧ ∀ᶠ y in 𝓝 x, y ∈ E → y.2.2 = x.2.2

theorem isolate_tests (iso : trialIso) (te : Test E) (p : Trials) :
    ∀ᶠ x in 𝓝 p, isolatedTime E x → x.2.2 = p.2.2 := by
  obtain ⟨F,fin,a,s⟩ := te.signs
  obtain ⟨G,c,b,n⟩ := analytic_zero_tests fin a
  have allG : ∀ᶠ x in 𝓝 p, ∀ g ∈ G, g x = 0 →
      (∀ᶠ y in 𝓝 x, g y = 0 → y.2.2 = x.2.2) → x.2.2 = p.2.2 :=
    (eventually_all_finite c).mpr fun g m => iso p g (b g m p (mem_univ p))
  filter_upwards [allG] with x hx
  rintro ⟨e,loc⟩
  obtain ⟨g,m,h,q⟩ := n x
  apply hx g m h
  filter_upwards [loc,q] with y hy k
  exact fun u => hy ((s x y (k u)).mp e)

theorem finite_of_isolates (iso : trialIso) (bd : Bornology.IsBounded E) (te : Test E) :
    (localValues E).Finite := by
  let U (p : Trials) := interior {x : Trials | isolatedTime E x → x.2.2 = p.2.2}
  have cover : closure E ⊆ ⋃ p, U p := by
    intro p _
    exact mem_iUnion.mpr ⟨p,mem_interior_iff_mem_nhds.mpr (isolate_tests iso te p)⟩
  obtain ⟨s,c⟩ := bd.isCompact_closure.elim_finite_subcover U (fun _ => isOpen_interior) cover
  apply (s.finite_toSet.image (fun z : Trials => z.2.2)).subset
  rintro t ⟨W,op,⟨x,w,e⟩,same⟩
  obtain ⟨p,m,q⟩ := mem_iUnion₂.mp (c (subset_closure e))
  have h := same x ⟨w,e⟩
  have loc : isolatedTime E x := by
    refine ⟨e,?_⟩
    filter_upwards [op.mem_nhds w] with y hy
    exact fun k => (same y ⟨hy,k⟩).trans h.symm
  have l : x.2.2 = p.2.2 := interior_subset q loc
  exact ⟨p,m,l.symm.trans h⟩

#print axioms isolate_tests
#print axioms finite_of_isolates
end Wedge.Local
