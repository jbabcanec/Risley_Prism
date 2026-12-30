import MinimumThree

/-! One generic set for the nine-position experiment. -/
noncomputable section
namespace Wedge.ShortStacks
open Wedge.AnalyticOptics Wedge.Candidates Wedge.Sampling

structure NineReadings (s : ℝ) (x : Record.Parameters) : Prop where
  localIdentification : ∃ U : Set Record.Parameters, IsOpen U ∧ x ∈ U ∧
    U ⊆ Record.domain (clock s 17) ∧ Set.InjOn (Record.trace (clock s 9)) U
  original : windowAt s x → x ∈ fiber s 9 x
  finite : Set.Finite (fiber s 9 x)
  active : ∀ y ∈ fiber s 9 x, ∀ i : Fin 3,
    ((Record.unpack y).rotor i).wedge ≠ 0 ∧ 1 < ((Record.unpack y).rotor i).glass
  noPair : ∀ w : Pair, w.Valid s →
    ¬ ∀ i, Record.trace (clock s 9) x i = (w.last (clock s 9 i)).y
  noSingle : ∀ w : Single, w.Valid s →
    ¬ ∀ i, Record.trace (clock s 9) x i = (w.last (clock s 9 i)).y

/-- Relative to the open strict seventeen-tick chart. No statement about
a particular noisy input or the uniqueness of distant candidates. -/
theorem nine_readings (s : ℝ) (hs : 0 < s) :
    ∃ G : Set Record.Parameters, IsOpen G ∧ G ⊆ allowedAt s ∧
      allowedAt s ⊆ closure G ∧ ∀ x ∈ G, NineReadings s x := by
  obtain ⟨U,op,sub,dense,identified⟩ := generic_nine_at_rate s hs
  obtain ⟨V,oq,_,denseV,active⟩ := generic_active_wedges s hs
  refine ⟨U ∩ V,op.inter oq,fun _ h => sub h.1,?_,?_⟩
  · intro x hx
    rw [mem_closure_iff]
    intro W ow wx
    obtain ⟨u,wu,hu⟩ := mem_closure_iff.mp (dense hx) _ ow wx
    obtain ⟨v,⟨wv,hv⟩,h⟩ := mem_closure_iff.mp (denseV (sub hu)) _ (ow.inter op) ⟨wu,hu⟩
    exact ⟨v,wv,hv,h⟩
  · intro x hx
    have hx' := sub hx.1
    obtain ⟨f,act⟩ := active x hx.2 9 le_rfl
    refine ⟨identified x hx.1,fun w => ⟨hx'.1, fun i => (hx'.2 i).le,w,rfl⟩,f,act,?_,?_⟩
    · intro w v eq
      exact (act _ (w.embed hs v eq) 0).1 rfl
    · intro w v eq
      exact (act _ (w.embed hs v eq) 0).1 rfl

#print axioms nine_readings
end Wedge.ShortStacks

