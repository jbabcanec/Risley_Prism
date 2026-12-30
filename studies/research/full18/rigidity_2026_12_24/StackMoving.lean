import StackIncidence

/-! Sharing a screen position, or a transmitted transverse momentum up
to sign, transfers nonconstancy between phase multipliers. No rate or
nonvanishing derivative assumption on the second side is needed. -/
noncomputable section
namespace Wedge.Cover
open Wedge.Terminal Wedge.RotorAlignment Wedge.Radicals
open Wedge.LastAxis Wedge.Angular Wedge.Spatial Wedge.Graph
variable {L : Type} [Field L] [CharZero L]
set_option maxHeartbeats 1700000

theorem phase_moving {C : Subfield L} [IsAlgClosed C] {I : L} {a b : Stage L}
    (ci : (constants C.subtype).mem I) (hi : I*I = -1)
    (fa : StageFacts a) (fb : StageFacts b) (ga : StageGeneric a) (gb : StageGeneric b)
    (A : Fixed (constants C.subtype) a) (B : Fixed (constants C.subtype) b)
    (ua : (constants C.subtype).mem (dot a.u a.u))
    (ub : (constants C.subtype).mem (dot b.u b.u))
    (same : a.y = b.y ∨ ∃ τ, τ*τ = 1 ∧ out b = scale τ (out a))
    (moving : ¬ (constants C.subtype).mem (phase I a.u)) :
    ¬ (constants C.subtype).mem (phase I b.u) := by
  let F := constants C.subtype
  have sq : SquareClosed F := by
    intro x hx
    exact radical_constant (by decide : 0 < 2) (by rw [pow_two]; exact hx)
  intro hy
  have bu := face_from_phase ci hi gb.u2 ub hy
  obtain ⟨_,oq,sy⟩ := known_exit sq B fb bu
  have v : F.vec a.u := by
    rcases same with h | ⟨τ,ht,e⟩
    · rw [← h] at sy
      exact face_from_screen sq A fa ga ua sy
    · have t : F.mem τ := sq τ (by rw [ht]; exact F.one)
      have rev : out a = scale τ (out b) := by
        rw [e]
        simp only [scale,← mul_assoc,ht,one_mul]
      apply face_from_out sq A fa ga ua
      rw [rev]
      exact ⟨F.mul t oq.1,F.mul t oq.2⟩
  exact moving (F.add v.1 (F.mul ci v.2))

#print axioms phase_moving
end Wedge.Cover
