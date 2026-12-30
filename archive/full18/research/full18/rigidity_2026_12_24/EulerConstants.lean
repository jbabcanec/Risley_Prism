import SliceAlgebra
import Mathlib.FieldTheory.IsAlgClosed.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring

/-! A single Euler direction supplies a closed coefficient field.
A rational angular derivative produces a common power relation for
the two angular coordinates, even on a nontrivial algebraic branch. -/
noncomputable section
namespace Wedge.Flow
open Wedge.EulerExponents
open scoped IntermediateField
local notation "Diff" => Wedge.EulerExponents.Derivation
variable {L : Type} [Field L]
set_option maxHeartbeats 1600000

def constantsOf (δ : Diff L) : Subfield L where
  carrier := {x | δ.D x = 0}
  zero_mem' := δ.zero
  one_mem' := δ.one
  add_mem' := by
    intro x y dx dy
    change δ.D x = 0 at dx
    change δ.D y = 0 at dy
    change δ.D (x+y) = 0
    rw [δ.add,dx,dy,add_zero]
  mul_mem' := by
    intro x y dx dy
    change δ.D x = 0 at dx
    change δ.D y = 0 at dy
    change δ.D (x*y) = 0
    rw [δ.mul,dx,dy,zero_mul,mul_zero,add_zero]
  neg_mem' := by
    intro x dx
    change δ.D x = 0 at dx
    change δ.D (-x) = 0
    rw [← zero_sub,δ.sub,δ.zero,dx,sub_zero]
  inv_mem' := by
    intro x dx
    change δ.D x = 0 at dx
    change δ.D x⁻¹ = 0
    by_cases h : x = 0
    · rw [h,inv_zero,δ.zero]
    have e := δ.mul x x⁻¹
    rw [mul_inv_cancel₀ h,δ.one,dx,zero_mul,zero_add] at e
    exact (mul_eq_zero.mp e.symm).resolve_left h

theorem constant_closed [CharZero L] [IsAlgClosed L] (δ : Diff L) :
    IsAlgClosed (constantsOf δ) := by
  apply IsAlgClosed.of_exists_root
  intro p _ irr
  obtain ⟨z,hz⟩ := IsAlgClosed.exists_aeval_eq_zero L p (Polynomial.degree_pos_of_irreducible irr).ne'
  have fix (x : constantsOf δ) : δ.D (algebraMap (constantsOf δ) L x) = 0 := x.property
  let D : L →ₗ[constantsOf δ] L := {
    toFun := δ.D
    map_add' := δ.add
    map_smul' := by
      intro c z
      change δ.D (c • z) = c • δ.D z
      rw [Algebra.smul_def,Algebra.smul_def,δ.mul,fix,zero_mul,zero_add] }
  let d : _root_.Derivation (constantsOf δ) L L := _root_.Derivation.mk' D (by
    intro a b
    change δ.D (a*b)=a*δ.D b+b*δ.D a
    rw [δ.mul,mul_comm (δ.D a),add_comm])
  have e := d.map_aeval p z
  rw [hz,map_zero,smul_eq_mul] at e
  have dz : δ.D z = 0 := (mul_eq_zero.mp e.symm).resolve_left
    (irr.separable.aeval_derivative_ne_zero hz)
  let w : constantsOf δ := ⟨z,dz⟩
  refine ⟨w,?_⟩
  apply (constantsOf δ).subtype.injective
  rw [map_zero,← Polynomial.eval₂_at_apply]
  exact hz

theorem negative (δ : Diff L) {x c : L} (n : x ≠ 0) (dx : δ.D x = c*x) :
    δ.D x⁻¹ = (-c)*x⁻¹ := by
  have e := δ.mul x x⁻¹
  rw [mul_inv_cancel₀ n,δ.one,dx,mul_assoc,mul_inv_cancel₀ n,mul_one] at e
  apply mul_left_cancel₀ n
  rw [mul_left_comm x (-c),mul_inv_cancel₀ n]
  grind only

theorem powers (δ : Diff L) {x c : L} (n : x ≠ 0) (dx : δ.D x = c*x) (k : ℤ) :
    δ.D (x^k) = (k:L)*c*x^k := by
  cases k with
  | ofNat k => simpa only [Int.ofNat_eq_natCast,Int.cast_natCast,zpow_natCast] using δ.eigenPower x c dx k
  | negSucc k =>
    rw [zpow_negSucc,← inv_pow,δ.eigenPower _ _ (negative δ n dx)]
    simp only [Int.cast_negSucc,Nat.cast_add,Nat.cast_one]
    ring

theorem ratio_frozen (δ : Diff L) {x y r : L} (nx : x ≠ 0)
    (dx : δ.D x = x) (dy : δ.D y = r*y) {m : ℕ} {n : ℤ} (eq : (m:L)*r = n) :
    δ.D (y^m / x^n) = 0 := by
  have e := powers δ nx (show δ.D x = 1*x by rw [dx,one_mul]) n
  rw [mul_one] at e
  rw [div_eq_mul_inv,δ.mul,negative δ (zpow_ne_zero _ nx) e,δ.eigenPower y r dy,eq]
  ring

variable [CharZero L]
theorem commensurate (δ : Diff L) {x y r : L} (nx : x ≠ 0) (ny : y ≠ 0)
    (dx : δ.D x = x) (dy : δ.D y = r*y) (dr : δ.D r = 0) (nr : r ≠ 0)
    (alg : IsAlgebraic (constantsOf δ)⟮x⟯ y) :
    ∃ (m : ℕ) (n : ℤ) (c : constantsOf δ), 0 < m ∧ n ≠ 0 ∧
      y^m = (c : L) * x^n := by
  have fixed (v : constantsOf δ) : δ.D (algebraMap (constantsOf δ) L v) = 0 := v.property
  obtain ⟨p,q,nq,nq',eq⟩ := SliceAlgebra.fromAlgebraic δ fixed nx ny dr dx dy alg
  have np : p ≠ 0 := by rintro rfl; simp [eq] at nr
  have h : ∃ (m : ℕ) (n : ℤ), 0 < m ∧ n ≠ 0 ∧ (m:L)*r=n := by
    rcases lt_or_gt_of_ne nq with neg | pos
    · refine ⟨(-q).toNat,-p,by omega,neg_ne_zero.mpr np,?_⟩
      rw [← Int.cast_natCast,Int.toNat_of_nonneg (by omega),Int.cast_neg,Int.cast_neg,
        eq,neg_mul,mul_div_cancel₀ _ nq']
    · refine ⟨q.toNat,p,by omega,np,?_⟩
      rw [← Int.cast_natCast,Int.toNat_of_nonneg pos.le,eq,mul_div_cancel₀ _ nq']
  obtain ⟨m,n,hm,hn,e⟩ := h
  exact ⟨m,n,⟨_,ratio_frozen δ nx dx dy e⟩,hm,hn,(div_mul_cancel₀ _ (zpow_ne_zero _ nx)).symm⟩

#print axioms constant_closed
#print axioms negative
#print axioms powers
#print axioms ratio_frozen
#print axioms commensurate
end Wedge.Flow
