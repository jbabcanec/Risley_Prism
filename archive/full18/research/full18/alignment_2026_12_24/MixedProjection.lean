import MixedFields

/-! A nonzero rescaling and translation of the first rotor projection
admits the same simple-root test as the original Snell radical. -/
noncomputable section
namespace Wedge.Mixed
open Wedge.Cover Wedge.Flow Wedge.Graph Wedge.LastAxis Wedge.Angular Wedge.Terminal
open Wedge.OpticalDescent Wedge.Radicals Wedge.Ordered Wedge.Impact Wedge.Spatial
local notation "Diff" => Wedge.EulerExponents.Derivation
set_option maxHeartbeats 2400000
set_option maxRecDepth 4500
variable {L : Type} [Field L]

open Wedge.RotorRadical Wedge.RotorAlignment
variable {K : Type} [Field K] [CharZero K] [CharZero L] [IsAlgClosed K]
variable {φ : RatFunc K →+* L} {a : Stage L}

omit [IsAlgClosed K] in
theorem power_modes (t : Turn φ a) (inc : dot a.q a.q ≠ 0) :
    ∃ A B : K, A ≠ 0 ∧ B ≠ 0 ∧
      dot a.u a.q = φ (realMode A B t.m) := by
  obtain ⟨⟨x,hx⟩,⟨y,hy⟩⟩ := t.fixed.q
  have hu : a.u = (φ (realMode (t.s/2) (t.s/2) t.m),φ (imagMode (t.s/2) (t.s/2) t.i t.m)) := by
    rw [t.face]
    apply Prod.ext <;>
      simp only [scale,system,wave,emb,RingHom.comp_apply,realMode,imagMode,
        map_add,map_mul,map_sub,map_div₀,map_ofNat,map_pow,zpow_natCast,zpow_neg] <;>
      ring
  have nq : x*x+y*y ≠ 0 := by
    intro h
    apply inc
    change a.q.1*a.q.1+a.q.2*a.q.2 = 0
    rw [← hx,← hy]
    have hh := congrArg (emb φ) h
    simp only [map_add,map_mul,map_zero] at hh
    exact hh
  have nt := div_ne_zero t.nz two_ne_zero
  obtain ⟨ha,hb⟩ := modeCoefficients t.hi nt nt nq
  refine ⟨_,_,ha,hb,?_⟩
  rw [realMode,← modeProjection,hu,dot,← hx,← hy]
  simp only [map_add,map_mul]

theorem projection_not_square (t : Turn φ a) (inc : dot a.q a.q ≠ 0)
    {b j w y : L} (fb : (frozenBase φ).mem b) (fj : (frozenBase φ).mem j)
    (fw : (frozenBase φ).mem w) (nb : b ≠ 0) (nj : j ≠ 0) (nw : w ≠ 0)
    (fy : (rotorBase φ).mem y) :
    y*y ≠ (b - w*dot a.u a.q)^2 - j := by
  obtain ⟨A,B,hA,hB,hp⟩ := power_modes t inc
  obtain ⟨H,rfl⟩ := fb
  obtain ⟨J,rfl⟩ := fj
  obtain ⟨W,rfl⟩ := fw
  obtain ⟨r,rfl⟩ := fy
  obtain ⟨d,hd⟩ := IsAlgClosed.exists_pow_nat_eq J (n:=2) (by decide)
  rw [pow_two] at hd
  have nh : H ≠ 0 := fun e => nb (by rw [e,map_zero,map_zero])
  have nd : d ≠ 0 := fun e => nj (by rw [← hd,e,zero_mul,map_zero,map_zero])
  have ns : W ≠ 0 := fun e => nw (by rw [e,map_zero,map_zero])
  intro eq
  apply nonsquare t.pos (mul_ne_zero ns hA) (mul_ne_zero ns hB) nh nd r
  apply φ.injective
  rw [map_mul,eq,hp,radicand,← map_mul (RatFunc.C : K →+* RatFunc K) d d,hd]
  simp only [realMode,map_add,map_sub,map_pow,map_mul,map_div₀]
  ring

#print axioms power_modes
#print axioms projection_not_square
end Wedge.Mixed
