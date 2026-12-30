import MixedFields

/-! An algebraic parameter on a positive power cover. Every phase
whose velocity is an integer multiple of its velocity belongs to
the rational function field of this parameter. -/
noncomputable section
namespace Wedge.Mixed
open Wedge.Cover Wedge.Flow Wedge.Graph Wedge.LastAxis Wedge.Angular Wedge.Terminal
open Wedge.OpticalDescent Wedge.Radicals Wedge.Ordered Wedge.Impact Wedge.Spatial
local notation "Diff" => Wedge.EulerExponents.Derivation
set_option maxHeartbeats 2400000
set_option maxRecDepth 4500
variable {L : Type} [Field L]

open Wedge.RotorRadical Wedge.RotorAlignment
variable {δ : Diff L} {I z r s : L}

theorem parameter_rate {m : ℕ} (nz : z ≠ 0) (ns : s ≠ 0) (ds : δ.D s = 0)
    (eq : δ.D (s*z^m) = r*(s*z^m)) :
    ∃ a : L, δ.D z = a*z ∧ (m:L)*a = r := by
  let a := δ.D z / z
  have e : δ.D z = a*z := (div_mul_cancel₀ _ nz).symm
  rw [δ.mul,ds,zero_mul,zero_add,δ.eigenPower z a e] at eq
  exact ⟨a,e,mul_right_cancel₀ (mul_ne_zero ns (pow_ne_zero m nz))
    (by rw [mul_left_comm ((m:L)*a),eq])⟩

theorem rate_member {φ : RatFunc (constantsOf δ) →+* L}
    (e : emb φ = (constantsOf δ).subtype) (p : φ RatFunc.X = z)
    {a y : L} (nz : z ≠ 0) (dz : δ.D z = a*z) {k : ℤ}
    (dy : δ.D y = (k:L)*a*y) : (rotorBase φ).mem y := by
  have h := powers δ nz dz k
  have d : δ.D (y / z^k) = 0 := by
    rw [div_eq_mul_inv,δ.mul,dy,negative δ (zpow_ne_zero _ nz) h]
    ring
  let c : constantsOf δ := ⟨_,d⟩
  refine ⟨RatFunc.C c * RatFunc.X^k,?_⟩
  rw [map_mul,map_zpow₀,p]
  change emb φ c * z^k = _
  rw [e]
  exact div_mul_cancel₀ _ (zpow_ne_zero _ nz)

theorem span_parameter {φ : RatFunc (constantsOf δ) →+* L}
    (e : emb φ = (constantsOf δ).subtype) {S : Set L}
    (sub : ∀ x ∈ S, (rotorBase φ).mem x) {y : L} (h : (span δ S).mem y) :
    (rotorBase φ).mem y := by
  let g : RatFunc (constantsOf δ) →ₐ[constantsOf δ] L :=
    { φ with commutes' := fun x => DFunLike.congr_fun e x }
  have inc : IntermediateField.adjoin (constantsOf δ) S ≤ g.fieldRange := by
    apply IntermediateField.adjoin_le_iff.mpr
    intro x hx
    exact AlgHom.mem_fieldRange.mpr (sub x hx)
  obtain ⟨z,rfl⟩ := h
  exact AlgHom.mem_fieldRange.mp (inc z.property)

#print axioms parameter_rate
#print axioms rate_member
#print axioms span_parameter
end Wedge.Mixed
