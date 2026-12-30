import MixedLine
import MixedBlock

/-! Put all moving faces on one algebraic curve over the constants
of the scanner in which the new magnitude has been omitted. -/
noncomputable section
namespace Wedge.Mixed
open Wedge.Cover Wedge.Flow Wedge.Graph Wedge.LastAxis Wedge.Angular Wedge.Terminal
open Wedge.OpticalDescent Wedge.Radicals Wedge.Ordered Wedge.Impact Wedge.Spatial
local notation "Diff" => Wedge.EulerExponents.Derivation
set_option maxHeartbeats 2400000
set_option maxRecDepth 4500
variable {L : Type} [Field L]

open Wedge.EulerExponents
variable {δ : Diff L} {z y r s : L}

theorem ratio_order [CharZero L] (nz : z ≠ 0) (dz : δ.D z = r*z) (nr : r ≠ 0)
    (rr : RationalExponent r) (dy : δ.D y = s*y) (rs : RationalExponent s) :
    ∃ (m : ℕ) (k : ℤ), 0 < m ∧ y^m / z^k ∈ constantsOf δ := by
  obtain ⟨m,_,k,hm,_,hk⟩ := common_orders nr rr rs
  have e := powers δ nz dz k
  refine ⟨m,k,hm,?_⟩
  change δ.D (y^m / z^k) = 0
  rw [div_eq_mul_inv,δ.mul,δ.eigenPower y s dy,negative δ (zpow_ne_zero _ nz) e,hk]
  ring

theorem scalar_inside {K : Subfield L} {x : L} (h : x ∈ K) :
    (constants K.subtype).mem x := ⟨⟨_,h⟩,rfl⟩

theorem scalar_mem {K : Subfield L} {x : L} (h : (constants K.subtype).mem x) :
    x ∈ K := by
  obtain ⟨u,rfl⟩ := h
  exact u.property

theorem radical_mem {K : Subfield L} [IsAlgClosed K] {x : L} {m : ℕ} (p : 0 < m)
    (h : x^m ∈ K) : x ∈ K :=
  scalar_mem (radical_constant p (scalar_inside h))

theorem square_mem {K : Subfield L} [IsAlgClosed K] {x : L} (h : x*x ∈ K) : x ∈ K :=
  radical_mem (by decide : 0 < 2) (by rw [pow_two]; exact h)

variable [IsAlgClosed L] {K : Subfield L}

theorem target_line [CharZero L] (nz : z ≠ 0) (dz : δ.D z = r*z) (nr : r ≠ 0)
    (rr : RationalExponent r) (dy : δ.D y = s*y) (rs : RationalExponent s)
    (kz : z ∈ K) (ky : y ∈ K) : y ∈ line (constantsOf δ ⊓ K) z := by
  let F := constantsOf δ ⊓ K
  let M := line F z
  let : IsAlgClosed M := line_closed F z
  obtain ⟨m,k,p,h⟩ := ratio_order nz dz nr rr dy rs
  have q : y^m / z^k ∈ F := ⟨h,K.div_mem (K.pow_mem ky m) (K.zpow_mem kz k)⟩
  apply radical_mem p
  exact (div_mul_cancel₀ (y^m) (zpow_ne_zero _ nz)) ▸ M.mul_mem (line_base F z q)
    (M.zpow_mem (line_self F z) k)

variable [CharZero L]

theorem source_line (nz : z ≠ 0) (dz : δ.D z = r*z) (nr : r ≠ 0)
    (rr : RationalExponent r) (dy : δ.D y = y) :
    y ∈ composite (constantsOf δ) (line (constantsOf δ ⊓ K) z) := by
  let C := constantsOf δ
  let F := C ⊓ K
  let M := line F z
  let : IsAlgClosed M := line_closed F z
  let : IsAlgClosed C := constant_closed δ
  have one : RationalExponent (1:L) := ⟨1,1,one_ne_zero,by simp,by simp⟩
  obtain ⟨m,k,p,h⟩ := ratio_order nz dz nr rr (show δ.D y = 1*y by rw [one_mul,dy]) one
  obtain ⟨w,hw⟩ := IsAlgClosed.exists_pow_nat_eq (⟨z^k,M.zpow_mem (line_self F z) k⟩ : M) p
  have e : (w:L)^m = z^k := by
    have t := congrArg M.subtype hw
    rw [map_pow] at t
    exact t
  have nw : (w:L) ≠ 0 := fun a => zpow_ne_zero k nz (by rw [← e,a,zero_pow p.ne'])
  have f : y / (w:L) ∈ C := radical_mem p (by rw [div_pow,e]; exact h)
  have g := (composite C M).mul_mem (comp_left C M f) (comp_right C M w.property)
  rwa [div_mul_cancel₀ _ nw] at g

#print axioms ratio_order
#print axioms scalar_inside
#print axioms scalar_mem
#print axioms radical_mem
#print axioms square_mem
#print axioms target_line
#print axioms source_line
end Wedge.Mixed
