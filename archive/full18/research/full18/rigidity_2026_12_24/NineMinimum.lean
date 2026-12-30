import NineActive
import NineStacks

/-! Wedge-count exclusion without imposing transmission at any
unobserved times. All competing scanners can choose their own beam,
rotor settings and positive travel distances. -/
noncomputable section
namespace Wedge.Nine
open Wedge.AnalyticOptics Wedge.Sampling Wedge.ShortStacks

structure Conclusions (s : ℝ) (x : Record.Parameters) : Prop where
  finite : Set.Finite (solutions s x)
  active : ∀ y ∈ solutions s x, ∀ i : Fin 3,
    ((Record.unpack y).rotor i).wedge ≠ 0 ∧ 1 < ((Record.unpack y).rotor i).glass
  noPair : ∀ w : Pair, w.ValidNine s →
    ¬ ∀ i, Record.trace (clock s 9) x i = (w.last (clock s 9 i)).y
  noSingle : ∀ w : Single, w.ValidNine s →
    ¬ ∀ i, Record.trace (clock s 9) x i = (w.last (clock s 9 i)).y

theorem minimumThree {s : ℝ} (hs : 0 < s) :
    ∃ G : Set Record.Parameters, IsOpen G ∧ G ⊆ generators s ∧
      generators s ⊆ closure G ∧ ∀ x ∈ G, Conclusions s x := by
  obtain ⟨G,op,sub,dense,fin⟩ := native_finite hs
  refine ⟨G,op,sub,dense,?_⟩
  intro x hx
  have h := fin x hx
  refine ⟨h,fun _ hy => all_active h hy,?_,?_⟩
  · intro w v eq
    exact (all_active h (w.embedNine hs v eq) 0).1 rfl
  · intro w v eq
    exact (all_active h (w.embedNine hs v eq) 0).1 rfl

#print axioms minimumThree
end Wedge.Nine
