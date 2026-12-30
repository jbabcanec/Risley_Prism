import MixedLevels
import MixedSplit

/-! Apply the moving-level exclusions to the terminal glass and
exit radicals. The glass field can differ from the wedge field. -/
noncomputable section
namespace Wedge.Mixed
open Wedge.Cover Wedge.Flow Wedge.Graph Wedge.LastAxis Wedge.Angular Wedge.Terminal
open Wedge.OpticalDescent Wedge.Radicals Wedge.Ordered Wedge.Impact Wedge.Spatial
local notation "Diff" => Wedge.EulerExponents.Derivation
set_option maxHeartbeats 2400000
set_option maxRecDepth 4500
variable {L : Type} [Field L]

variable [CharZero L] [IsAlgClosed L] {C F M : Subfield L}
variable {I N A H W s z R x y v : L}

theorem glass_curve (sub : F ≤ C) (hI : I*I = -1) (ci : I ∈ C)
    (tx : Transcendental C A) (cn : N ∈ C) (ng : N ∉ line F z)
    (ax : A ∈ line F z) (sq : H*H = N-A) :
    H ∉ composite C (line F z) := by
  have e : I*H*(I*H) = A-N := by rw [mul_mul_mul_comm,hI,sq]; ring
  rw [← line_out sub ax tx] at ng ⊢
  intro h
  exact glass_nonsquare sub tx cn ng e
    ((composite C (line F A)).mul_mem (comp_left C _ ci) h)

theorem split_curve (sub : F ≤ C) (large : C ≤ M) (cs : s ∈ C)
    (ns : s ∉ line F z) (kc : IsAlgClosed C) (kx : x ∈ line F z) (ky : y ∈ line F z) (kv : v ∈ line F z)
    (nv : v ≠ 0) (ne : x ≠ y) (sq : R*R = v*(s-x)*(s-y)) (outside : x ∉ M) :
    R ∉ composite C (line F z) := by
  have tx : Transcendental C x := by
    intro a
    exact outside (large (field_mem a))
  rw [← line_out sub kx tx] at ns ky kv ⊢
  exact split_nonsquare sub tx cs ns ky kv nv ne sq

theorem exit_curve (sub : F ≤ C) (large : C ≤ M) (cs : s ∈ C)
    (ns : s ∉ line F z) (kc : IsAlgClosed C)
    (w : W ∈ M) (wn : W ≠ 0) (n : N ∈ C) (outside : H ∉ M)
    (nv : v ≠ 0) (ne : x ≠ y) (kx : x ∈ line F z) (ky : y ∈ line F z)
    (kv : v ∈ line F z) (split : SplitKick A H N W v x y)
    (sq : R*R = v*(s-x)*(s-y)) :
    R ∉ composite C (line F z) := by
  have vm : v ∈ M := by
    rw [split.leading]
    exact M.sub_mem (M.mul_mem w w) (M.sub_mem (large n) M.one_mem)
  have nh : ¬ (constants M.subtype).mem H := fun a => outside (scalar_mem a)
  rcases split.moving (constants M.subtype) (scalar_inside w) (scalar_inside vm)
    nh two_ne_zero wn with a|b
  · exact split_curve sub large cs ns kc kx ky kv nv ne sq (fun u => a (scalar_inside u))
  · have eq : R*R = v*(s-y)*(s-x) := by rw [sq]; ring
    exact split_curve sub large cs ns kc ky kx kv nv ne.symm eq (fun u => b (scalar_inside u))

#print axioms glass_curve
#print axioms split_curve
#print axioms exit_curve
end Wedge.Mixed
