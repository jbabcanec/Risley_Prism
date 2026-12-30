import MixedGlass
import MixedKick

/-! Resolve the middle direction using only the native generic
inequalities, without a second tower assumption. -/
noncomputable section
namespace Wedge.Mixed
open Wedge.Cover Wedge.Flow Wedge.Graph Wedge.LastAxis Wedge.Angular Wedge.Terminal
open Wedge.OpticalDescent Wedge.Radicals Wedge.Ordered Wedge.Impact Wedge.Spatial
local notation "Diff" => Wedge.EulerExponents.Derivation
set_option maxHeartbeats 2400000
set_option maxRecDepth 4500
variable {L : Type} [Field L]

open Wedge.RotorRadical
variable [CharZero L] [IsAlgClosed L] {δ : Diff L} {I : L} {X Y : Tick L}

theorem middle_resolved (hI : I*I = -1) (rx : PhysicalTick X) (ry : PhysicalTick Y)
    {τ : L} (ht : τ*τ = 1) (same : out Y.b = scale τ (out X.b))
    (act : Block δ I X Y 1) (fresh : Fresh Y.a (indexSq Y.b)) :
    δ.D (phase I Y.a.u) = 0 := by
  by_contra moving
  let : IsAlgClosed (constantsOf δ) := constant_closed δ
  obtain ⟨φ,e,⟨t⟩,sub⟩ := lower_cover hI rx ry act moving
  have base : frozenBase φ = frozen δ := by rw [frozen_eq,e]
  have wedge : (frozenBase φ).mem (dot Y.a.u Y.a.u) := by
    rw [base]; exact mem_fixed δ (act.second.norm 0)
  have index : (frozenBase φ).mem (indexSq Y.b) := by
    rw [base]; exact mem_fixed δ (act.second.glass 1)
  have fix := act.first.middle hI rx
    ((act.source 0).trans (if_neg (by decide : (0:Fin 3) ≠ 1)))
  have up {x : L} (h : (frozen δ).mem x) : (rotorBase φ).mem x :=
    frozenEmbedding φ _ (by rw [base]; exact h)
  have wx := face_from_phase (up (i_fixed δ hI)) hI rx.gb.u2
    (up (mem_fixed δ (act.first.norm 1))) (sub _ (by simp [lowerSet]))
  have wy := face_from_phase (up (i_fixed δ hI)) hI ry.gb.u2
    (up (mem_fixed δ (act.second.norm 1))) (sub _ (by simp [lowerSet]))
  apply glass_outside t ry.fa ry.fb ry.ga.q2 ry.stack.air2 wedge index fresh
  exact kick_glass (t.irrational ry.fa ry.ga.q2).2 ry.ab ry.stack.air2 ht same
    ⟨up fix.q.1,up fix.q.2⟩ wy wx (up fix.H) ry.fa ry.fb rx.fb

theorem from_fresh (hI : I*I = -1) (rx : PhysicalTick X) (ry : PhysicalTick Y)
    (screen : X.c.y = Y.c.y) (δ : Fin 3 → Diff L)
    (act : ∀ j, Block (δ j) I X Y j) (upper : Upper (δ 2) I X Y)
    (fresh : Fresh Y.a (indexSq Y.b)) : Nonempty (Axes X Y) := by
  have a := (act 2).action
  obtain ⟨last,_⟩ := last_motion hI rx ry screen a upper
  obtain ⟨τ,ht,signed⟩ := incident_sign last rx ry screen
  have still := middle_resolved hI rx ry ht signed (act 1) fresh
  exact axes hI rx ry screen δ (fun j => (act j).action)
    ⟨upper,fun h => False.elim (h still)⟩

#print axioms middle_resolved
#print axioms from_fresh
end Wedge.Mixed
