import NineNative
import MinimumThree

/-! Shorter scanners now need to be admissible only at the nine times.
Reuse the ray-preserving embeddings of ShortStacks and MinimumThree. -/
noncomputable section
namespace Wedge.ShortStacks
open Wedge.AnalyticOptics Wedge.Candidates Wedge.Terminal Wedge.Sampling
open Wedge.Readout.RealClock Wedge.Nine
set_option maxHeartbeats 1900000
set_option maxRecDepth 4000

namespace Pair
variable (w : Pair)

structure ValidNine (s : ℝ) : Prop where
  ax : Record.Principal w.beam.1
  ay : Record.Principal w.beam.2
  a : RotorOK s w.a
  b : RotorOK s w.b
  strict : ∀ i, (w.first (clock s 9 i)).Strict ∧ (w.last (clock s 9 i)).Strict

theorem embedNine {s : ℝ} (hs : 0 < s) (v : w.ValidNine s) {x : Record.Parameters}
    (eq : ∀ i, Record.trace (clock s 9) x i = (w.last (clock s 9 i)).y) :
    w.padded ∈ solutions s x := by
  have z : Record.Principal 0 := ⟨by linarith [Real.pi_pos],by positivity⟩
  refine ⟨⟨⟨?_,v.ax,v.ay⟩,?_⟩,?_,?_,?_⟩
  · intro i
    fin_cases i
    · exact z
    · exact v.a.tilt
    · exact v.b.tilt
  · intro i
    exact (w.realize _ (v.strict i).1 (v.strict i).2).1
  · intro i
    fin_cases i
    · exact le_rfl
    · exact v.a.index
    · exact v.b.index
  · intro j
    have zr : |(0:ℝ)| < s/2 := by rw [abs_zero]; positivity
    have zp : full 0 := ⟨le_rfl,by positivity⟩
    fin_cases j
    · exact zr
    · exact v.a.rate
    · exact v.b.rate
    · exact z
    · exact v.a.tilt
    · exact v.b.tilt
    · exact zp
    · exact v.a.start
    · exact v.b.start
    · exact v.ax
    · exact v.ay
  · funext i
    obtain ⟨ha,hb⟩ := v.strict i
    exact (eq i).trans (w.realize _ ha hb).2.symm

end Pair

namespace Single
variable (w : Single)

structure ValidNine (s : ℝ) : Prop where
  ax : Record.Principal w.beam.1
  ay : Record.Principal w.beam.2
  a : RotorOK s w.a
  strict : ∀ i, (w.last (clock s 9 i)).Strict

theorem embedNine {s : ℝ} (hs : 0 < s) (v : w.ValidNine s) {x : Record.Parameters}
    (eq : ∀ i, Record.trace (clock s 9) x i = (w.last (clock s 9 i)).y) :
    w.pair.padded ∈ solutions s x := by
  apply w.pair.embedNine hs
  · have z : Record.Principal 0 := ⟨by linarith [Real.pi_pos],by positivity⟩
    have zr : |(0:ℝ)| < s/2 := by rw [abs_zero]; positivity
    have zp : Wedge.Readout.RealClock.full 0 := ⟨le_rfl,by positivity⟩
    refine ⟨v.ax,v.ay,⟨zr,z,zp,le_rfl⟩,v.a,?_⟩
    intro i
    obtain ⟨a,b⟩ := w.pad _ (v.strict i)
    exact ⟨a,b.symm ▸ v.strict i⟩
  · intro i
    have h := v.strict i
    exact (eq i).trans (congrArg StageInput.y (w.pad _ h).2.symm)

end Single


#print axioms Pair.embedNine
#print axioms Single.embedNine
end Wedge.ShortStacks
