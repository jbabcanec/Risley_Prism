import TenUpper
noncomputable section
namespace Wedge.Publication
open Set Filter Topology Wedge.Specialization Wedge.Witness Wedge.Graph
open Wedge.Readout Wedge.Identification Wedge.Flow Wedge.Dimension
open Wedge.AnalyticOptics Wedge.AnalyticOptics.Record Wedge.Candidates
open Wedge.Sampling Wedge.Tenth
set_option maxHeartbeats 3000000
set_option maxRecDepth 5000
open Wedge.Fold Wedge.Fold.Physical Wedge.Arbitrary

theorem inner {B : ℝ} : prior B ⊆ box B := by
  rintro x ⟨v,_,_,w,p,g,d,h,a,b,c,e⟩
  refine ⟨fun i => (abs_of_pos (v i).1).trans_le (v i).2.le,
    fun i => ⟨(w i).1.le,(w i).2.le⟩,fun i => ⟨(p i).1.le,?_⟩,fun i => ⟨?_,?_⟩,
    ⟨?_,d.2.le⟩,⟨?_,h.2.le⟩,abs_le.mpr ⟨?_,?_⟩,abs_le.mpr ⟨?_,?_⟩,
    (abs_lt.mpr c).le,(abs_lt.mpr e).le⟩
  · linarith [(p i).2,Real.pi_pos]
  · linarith [(g i).1]
  · linarith [(g i).2]
  · linarith [d.1]
  · linarith [h.1]
  · linarith [a.1,Real.pi_pos]
  · linarith [a.2,Real.pi_pos]
  · linarith [b.1,Real.pi_pos]
  · linarith [b.2,Real.pi_pos]

theorem insufficient {m : ℕ} {τ : Fin m → ℝ} {B : ℝ} (a : OpenAmbiguity τ B) :
    ¬ identifies B τ := by
  obtain ⟨V,op,ne,h⟩ := a
  rintro ⟨E,small,g⟩
  have sub : V ⊆ E := by
    intro x hx
    obtain ⟨⟨b,d⟩,y,⟨b',d'⟩,n,e⟩ := h x hx
    by_contra z
    exact n (g x ⟨inner b,d⟩ z y ⟨inner b',d'⟩ e)
  exact ne.ne_empty (op.interior_eq.symm.trans (no_open (small.mono sub)))

theorem double_regular {τ : Times} {B : ℝ} (d : RegularMultiple τ (prior B)) :
    RegularMultiple τ (box B) := by
  obtain ⟨V,o,ne,h⟩ := d
  refine ⟨V,o,ne,?_⟩
  intro z hz
  obtain ⟨x,⟨b,a⟩,y,⟨b',a'⟩,n⟩ := h z hz
  exact ⟨x,⟨inner b,a⟩,y,⟨inner b',a'⟩,n⟩

#print axioms inner
#print axioms insufficient
#print axioms double_regular
end Wedge.Publication
