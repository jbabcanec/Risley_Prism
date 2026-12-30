import MixedUpper
import MixedLower

/-! Resolve the three axes in reverse physical order. Motion of earlier
faces on the other scanner is initially unrestricted. The two radical
tests are used only on genuinely mixed directions. -/
noncomputable section
namespace Wedge.Mixed
open Wedge.Cover Wedge.Flow Wedge.Graph Wedge.LastAxis Wedge.Angular Wedge.Terminal
open Wedge.OpticalDescent Wedge.Radicals Wedge.Ordered Wedge.Impact Wedge.Spatial
local notation "Diff" => Wedge.EulerExponents.Derivation
set_option maxHeartbeats 2400000
set_option maxRecDepth 4500
variable {L : Type} [Field L]

variable [CharZero L] [IsAlgClosed L] {I : L} {X Y : Tick L}

theorem incident_sign (last : Motion X.c Y.c) (rx : PhysicalTick X) (ry : PhysicalTick Y)
    (screen : X.c.y = Y.c.y) :
    ∃ τ : L, τ*τ = 1 ∧ out Y.b = scale τ (out X.b) := by
  obtain ⟨K,fk,ck,ak,φ,⟨v⟩⟩ := last.terminal rx.gc ry.gc
    (last.dependent rx.fc ry.fc rx.gc ry.gc (.inl screen))
  obtain ⟨_,_,_,_,τ,ht,agree⟩ := identifiedTerminal
    (v.harmonic rx.fc ry.fc rx.gc ry.gc) (by norm_num) (by norm_num) screen
  exact ⟨τ,ht,ry.stack.air3.symm.trans (agree.trans (congrArg (scale τ) rx.stack.air3))⟩

theorem axes (hI : I*I = -1) (rx : PhysicalTick X) (ry : PhysicalTick Y)
    (screen : X.c.y = Y.c.y) (δ : Fin 3 → Diff L)
    (action : ∀ j, Action (δ j) I X Y j) (tower : Towers δ I X Y) :
    Nonempty (Axes X Y) := by
  obtain ⟨last,_⟩ := last_motion hI rx ry screen (action 2) tower.upper
  obtain ⟨τ,ht,signed⟩ := incident_sign last rx ry screen
  obtain ⟨middle,hb⟩ := middle_motion hI rx ry ht signed (action 1) tower.lower
  obtain ⟨first,ha⟩ := (action 0).motion hI (action 0).first.initial (action 0).second.initial
  refine ⟨⟨first,middle,last,?_,?_⟩⟩
  · rw [ha]
    exact (action 0).first.glass 1
  · rw [hb]
    exact (action 1).first.glass 2

theorem ordered (hI : I*I = -1) (rx : PhysicalTick X) (ry : PhysicalTick Y)
    (screen : X.c.y = Y.c.y) (δ : Fin 3 → Diff L)
    (action : ∀ j, Action (δ j) I X Y j) (tower : Towers δ I X Y) :
    OrderedOptics X.a X.b X.c Y.a Y.b Y.c := by
  obtain ⟨ax⟩ := axes hI rx ry screen δ action tower
  exact optical_rigidity ax rx ry screen

#print axioms incident_sign
#print axioms axes
#print axioms ordered
end Wedge.Mixed
