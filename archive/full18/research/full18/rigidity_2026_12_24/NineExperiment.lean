import NineMinimum
import NineLocal

/-! One open dense set for the actual nine-time experiment. -/
noncomputable section
namespace Wedge.Nine
open Wedge.AnalyticOptics Wedge.Sampling
theorem local_at_rate (s : ℝ) (hs : 0 < s) :
    ∃ G : Set Record.Parameters, IsOpen G ∧ G ⊆ generators s ∧
      generators s ⊆ closure G ∧
      ∀ x ∈ G, ∃ U : Set Record.Parameters, IsOpen U ∧ x ∈ U ∧
        U ⊆ Record.domain (clock s 9) ∧ Set.InjOn (Record.trace (clock s 9)) U := by
  obtain ⟨G,op,sub,dense,result⟩ := localOpen
  refine ⟨scale (20 / s) ⁻¹' G,op.preimage (scale_continuous _),
    fun x hx => (generators_iff s x).mpr (sub hx), ?_, ?_⟩
  · intro x hx
    have u := dense ((generators_iff s x).mp hx)
    have im : scale (s / 20) '' G ⊆ scale (20 / s) ⁻¹' G := by
      rintro _ ⟨z,hz,rfl⟩
      change scale (20 / s) (scale (s / 20) z) ∈ G
      rwa [undo' hs]
    have q : scale (s / 20) (scale (20 / s) x) ∈ closure (scale (s / 20) '' G) :=
      image_closure_subset_closure_image (scale_continuous _) ⟨_,u,rfl⟩
    rw [undo hs] at q
    exact closure_mono im q
  · intro x hx
    obtain ⟨U,uo,ux,ud,inv⟩ := result (scale (20 / s) x) hx
    refine ⟨scale (20 / s) ⁻¹' U,uo.preimage (scale_continuous _),ux,
      fun y hy => (domain_eq s y 9).mp (ud hy), ?_⟩
    intro y hy z hz eq
    have h : scale (20 / s) y = scale (20 / s) z :=
      inv hy hz (by rw [trace_eq, trace_eq,eq])
    simpa only [undo hs] using congrArg (scale (s / 20)) h


/-- No assumptions at times other than the nine measurement times. -/
theorem nine_experiment (s : ℝ) (hs : 0 < s) :
    ∃ G : Set Record.Parameters, IsOpen G ∧ G ⊆ generators s ∧
      generators s ⊆ closure G ∧ ∀ x ∈ G, Conclusions s x ∧
      (Wedge.Candidates.windowAt s x → x ∈ solutions s x) ∧
      ∃ U : Set Record.Parameters, IsOpen U ∧ x ∈ U ∧
        U ⊆ Record.domain (clock s 9) ∧ Set.InjOn (Record.trace (clock s 9)) U := by
  obtain ⟨U,op,sub,dense,loc⟩ := local_at_rate s hs
  obtain ⟨V,oq,_,den,act⟩ := minimumThree hs
  refine ⟨U ∩ V,op.inter oq,fun _ h => sub h.1,?_,?_⟩
  · intro x hx
    rw [mem_closure_iff]
    intro W ow wx
    obtain ⟨u,wu,hu⟩ := mem_closure_iff.mp (dense hx) _ ow wx
    obtain ⟨v,⟨wv,hv⟩,h⟩ := mem_closure_iff.mp (den (sub hu)) _ (ow.inter op) ⟨wu,hu⟩
    exact ⟨v,wv,hv,h⟩
  · intro x hx
    have a := sub hx.1
    exact ⟨act x hx.2,fun w => ⟨a.1,fun i => (a.2 i).le,w,rfl⟩,loc x hx.1⟩

#print axioms local_at_rate
#print axioms nine_experiment
end Wedge.Nine
