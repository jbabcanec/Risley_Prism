import ShortStacks

/-! A genuine single stage is embedded in two, and a pair in three.
Each shorter instrument has its own beam and distances. -/
noncomputable section
namespace Wedge.ShortStacks
open Wedge.AnalyticOptics Wedge.Candidates Wedge.Terminal Wedge.Sampling
set_option maxHeartbeats 1500000
set_option maxRecDepth 4000

structure Single where
  p : Plane
  beam : Plane
  a : Record.Rotor
  d : ℝ

namespace Single
variable (w : Single)

def last (t : ℝ) : StageInput :=
  ⟨w.p,incident w.beam,Record.face w.a t,w.a.glass,w.d⟩

structure Valid (s : ℝ) : Prop where
  ax : Record.Principal w.beam.1
  ay : Record.Principal w.beam.2
  a : RotorOK s w.a
  strict : ∀ i, (w.last (clock s 17 i)).Strict

def pair : Pair :=
  ⟨back w.p (incident w.beam) 1,w.beam,⟨0,0,0,1⟩,w.a,1,w.d⟩

theorem pad (t : ℝ) (h : (w.last t).Strict) :
    (w.pair.first t).Strict ∧ w.pair.last t = w.last t := by
  have hf : Record.face w.pair.a t = (0,0) := by
    simp [pair,Record.face]
  have mid : (w.pair.first t).Strict ∧ (w.pair.first t).y = w.p ∧
      (w.pair.first t).Q = incident w.beam := by
    rw [Pair.first,hf]
    exact neutral _ _ zero_lt_one h.incident
  refine ⟨mid.1,?_⟩
  rw [Pair.last,mid.2.1,mid.2.2]
  rfl

theorem embed {s : ℝ} (hs : 0 < s) (v : w.Valid s) {x : Record.Parameters}
    (eq : ∀ i, Record.trace (clock s 9) x i = (w.last (clock s 9 i)).y) :
    w.pair.padded ∈ fiber s 9 x := by
  apply w.pair.embed hs
  · have z : Record.Principal 0 := ⟨by linarith [Real.pi_pos],by positivity⟩
    have zr : |(0:ℝ)| < s/2 := by rw [abs_zero]; positivity
    have zp : Wedge.Readout.RealClock.full 0 := ⟨le_rfl,by positivity⟩
    refine ⟨v.ax,v.ay,⟨zr,z,zp,le_rfl⟩,v.a,?_⟩
    intro i
    obtain ⟨a,b⟩ := w.pad _ (v.strict i)
    exact ⟨a,b.symm ▸ v.strict i⟩
  · intro i
    have h := v.strict (Fin.castLE (by decide : 9 ≤ 17) i)
    exact (eq i).trans (congrArg StageInput.y (w.pad _ h).2.symm)

end Single

/-- The shorter stacks have independent entrance points, launch angles,
rotor parameters and distances. Only time and the screen coordinates
are shared. They must transmit strictly at all seventeen clock ticks. -/
theorem generic_no_short_stack (s : ℝ) (hs : 0 < s) :
    ∃ G : Set Record.Parameters, IsOpen G ∧ G ⊆ allowedAt s ∧
      allowedAt s ⊆ closure G ∧ ∀ x ∈ G,
        (∀ w : Pair, w.Valid s →
          ¬ ∀ i, Record.trace (clock s 9) x i = (w.last (clock s 9 i)).y) ∧
        (∀ w : Single, w.Valid s →
          ¬ ∀ i, Record.trace (clock s 9) x i = (w.last (clock s 9 i)).y) := by
  obtain ⟨G,op,sub,dense,active⟩ := generic_nonzero_wedges s hs
  refine ⟨G,op,sub,dense,?_⟩
  intro x hx
  have nz := (active x hx 9 le_rfl).2
  constructor
  · intro w v eq
    exact nz _ (w.embed hs v eq) 0 rfl
  · intro w v eq
    exact nz _ (w.embed hs v eq) 0 rfl

#print axioms Single.pad
#print axioms Single.embed
#print axioms generic_no_short_stack
end Wedge.ShortStacks

