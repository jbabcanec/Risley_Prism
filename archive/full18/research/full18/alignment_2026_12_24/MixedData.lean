import MixedLine

/-! Optical conditions on the native scanner for the terminal stage.
Each field omits only one independent optical magnitude. -/
noncomputable section
namespace Wedge.Mixed
open Wedge.Cover Wedge.Flow Wedge.Graph Wedge.LastAxis Wedge.Angular Wedge.Terminal
open Wedge.OpticalDescent Wedge.Radicals Wedge.Ordered Wedge.Impact Wedge.Spatial
local notation "Diff" => Wedge.EulerExponents.Derivation
set_option maxHeartbeats 2400000
set_option maxRecDepth 4500
variable {L : Type} [Field L]


structure Earlier (K : Subfield L) (Y : Tick L) (e : L × L) : Prop where
  qx : Y.a.q.1 ∈ K
  qy : Y.a.q.2 ∈ K
  n₁ : indexSq Y.a ∈ K
  n₂ : indexSq Y.b ∈ K
  ax : Y.a.u.1 ∈ K
  ay : Y.a.u.2 ∈ K
  bx : Y.b.u.1 ∈ K
  by' : Y.b.u.2 ∈ K
  ex : e.1 ∈ K
  ey : e.2 ∈ K

structure UpperData (Y : Tick L) : Prop where
  middle : dot Y.b.u Y.b.u ≠ 1
  projection : dot Y.c.u Y.c.q ≠ 0
  leading : dot Y.c.u Y.c.q * dot Y.c.u Y.c.q -
    dot Y.c.u Y.c.u * (indexSq Y.c - 1) ≠ 0
  discriminant : dot Y.c.u Y.c.q * dot Y.c.u Y.c.q -
    dot Y.c.u Y.c.u * (indexSq Y.c - 1) + dot Y.c.u Y.c.u * Y.c.H * Y.c.H ≠ 0
  independent : ∃ (s : L) (e : L × L) (A B : Subfield L),
    s ≠ 0 ∧ dot e e = 1 ∧ Y.c.u = scale s e ∧
    IsAlgClosed A ∧ Earlier A Y e ∧ s ∈ A ∧ indexSq Y.c ∉ A ∧
    IsAlgClosed B ∧ Earlier B Y e ∧ indexSq Y.c ∈ B ∧ s ∉ B

#print axioms Earlier
#print axioms UpperData
end Wedge.Mixed
