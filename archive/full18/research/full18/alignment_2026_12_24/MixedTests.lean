import MixedCover
import MixedAxes

/-! The first exit test is automatic. The reduced criterion can also
be used when no independent second glass index is available. -/
noncomputable section
namespace Wedge.Mixed
open Wedge.Cover Wedge.Flow Wedge.Graph Wedge.LastAxis Wedge.Angular Wedge.Terminal
open Wedge.OpticalDescent Wedge.Radicals Wedge.Ordered Wedge.Impact Wedge.Spatial
local notation "Diff" => Wedge.EulerExponents.Derivation
set_option maxHeartbeats 2400000
set_option maxRecDepth 4500
variable {L : Type} [Field L]

variable {I : L} {X Y : Tick L}

def Second (δ : Diff L) (I : L) (X Y : Tick L) : Prop :=
  δ.D (phase I Y.a.u) ≠ 0 →
  ¬ (span δ (insert Y.b.H (insert Y.a.Z (lowerSet I X Y)))).mem (exit Y.b)

structure Tests (δ : Fin 3 → Diff L) (I : L) (X Y : Tick L) : Prop where
  upper : Upper (δ 2) I X Y
  lower : Second (δ 1) I X Y

structure Fresh (a : Stage L) (N : L) : Prop where
  nonzero : a.H*a.H+(N-1) ≠ 0
  simple : a.D*(a.H*a.H+(N-1)) - (indexSq a-1) ≠ 0
  center : (a.D-2)*(a.H*a.H+(N-1)) + (indexSq a-1) ≠ 0

variable [CharZero L] [IsAlgClosed L]

theorem tests (hI : I*I = -1) (rx : PhysicalTick X) (ry : PhysicalTick Y)
    (δ : Fin 3 → Diff L) (act : ∀ j, Block (δ j) I X Y j)
    (checks : Tests δ I X Y) : Towers δ I X Y :=
  ⟨checks.upper,fun h => ⟨first_exit hI rx ry (act 1) h,checks.lower h⟩⟩

theorem from_tests (hI : I*I = -1) (rx : PhysicalTick X) (ry : PhysicalTick Y)
    (screen : X.c.y = Y.c.y) (δ : Fin 3 → Diff L) (act : ∀ j, Block (δ j) I X Y j)
    (checks : Tests δ I X Y) : Nonempty (Axes X Y) :=
  axes hI rx ry screen δ (fun j => (act j).action) (tests hI rx ry δ act checks)

#print axioms tests
#print axioms from_tests
end Wedge.Mixed
