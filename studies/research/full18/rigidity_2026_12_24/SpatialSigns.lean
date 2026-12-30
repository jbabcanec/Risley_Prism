import SpatialImpact
import CoverRay

/-! Eliminate the signs without a field tower for the two axial roots.
The ratio of consecutive axial components cannot be constant along
the preceding rotor when the downstream glass differs from air. -/
noncomputable section
namespace Wedge.Impact
open Wedge.Terminal Wedge.Radicals Wedge.Spatial Wedge.LastAxis Wedge.Angular Wedge.Ordered
open Wedge.Graph Wedge.RotorRadical
variable {K L : Type} [Field K] [Field L]
set_option maxHeartbeats 2200000
set_option maxRecDepth 4000

def ClosedSquares (C : Base L) := ∀ z, C.mem (z*z) → C.mem z

theorem frozenSquares [IsAlgClosed K] (φ : RatFunc K →+* L) :
    ClosedSquares (frozenBase φ) := by
  rintro z ⟨u,h⟩
  obtain ⟨x,hx⟩ := IsAlgClosed.exists_pow_nat_eq u (n:=2) (by decide)
  rw [pow_two] at hx
  rw [← hx,map_mul,map_mul] at h
  have hh : (φ (RatFunc.C x)-z) * (φ (RatFunc.C x)+z) = 0 := by grind only
  rcases mul_eq_zero.mp hh with e | e
  · exact ⟨x,sub_eq_zero.mp e⟩
  · exact ⟨-x,by rw [map_neg,map_neg]; grind only⟩

theorem ratio {C F : Base L} {a c : Stage L} (v : ExitSlice a F)
    (up : ∀ {z}, C.mem z → F.mem z) (sq : ClosedSquares C)
    (air : unitOut a) (chain : c.q = out a)
    (next : C.mem (indexSq c)) (nn : indexSq c - 1 ≠ 0)
    {x : L} (hx : C.mem x) (eq : a.Z = x*c.H) : False := by
  have h : c.H*c.H - a.Z*a.Z = indexSq c - 1 := by
    unfold indexSq
    unfold unitOut at air
    rw [chain]
    grind only
  have he : (1-x*x)*(c.H*c.H) = indexSq c - 1 := by rw [← h,eq]; ring
  have ne : 1-x*x ≠ 0 := by
    intro z
    rw [z,zero_mul] at he
    exact nn he.symm
  have hc := C.div (C.sub next C.one) (C.sub C.one (C.mul hx hx)) ne
  rw [← he,mul_div_cancel_left₀ _ ne] at hc
  exact v.axial (up (eq.symm ▸ C.mul hx (sq _ hc) : C.mem a.Z))

theorem signed {a b : Stage L} {s : L} (m : Match a b s)
    (v : MovingLine a b) (same : a.y = b.y) :
    a.d = s*b.d ∧ b.p = advance a.p (3*(1-s)) a.r := by
  have hc := fieldCenters m v same
  have hd := distance m (.inl v.nx) same hc
  refine ⟨hd, ?_⟩
  simp only [Stage.c,center,advance,m.slope,scale,Prod.mk.injEq] at hc ⊢
  grind only

theorem recover {a b : Stage L} {s : L} (m : Match a b s)
    (v : MovingLine a b) (same : a.y = b.y) (one : s = 1) : Recovered a b := by
  obtain ⟨d,p⟩ := signed m v same
  have u := m.face
  have r := m.slope
  subst s
  simp [advance] at p
  simp only [scale,one_mul] at u r d
  have ha := flight_eq a.p a.r a.u a.d a.zeta m.va.hit m.va.hden
  have hb := flight_eq b.p b.r b.u b.d b.zeta m.vb.hit m.vb.hden
  rw [p,r,u,← d] at hb
  exact ⟨p.symm,u.symm,r.symm,d,by grind only,same⟩

variable [CharZero L]

theorem nextSign {a b c d : Stage L} {s t : L} {C F : Base L}
    (m : Match a b s) (n : Match c d t) (v : Upstream C F a b)
    (sq : ClosedSquares C) (nz : det a.q a.u ≠ 0)
    (chain : c.q = out a) (pa : c.p = a.y) (pb : d.p = b.y)
    (next : C.mem (indexSq c)) (nn : indexSq c - 1 ≠ 0)
    (move : MovingLine c d) (same : c.y = d.y) : t = 1 := by
  have p := (signed n move same).2
  let w := 3*(1-t)
  have shift : b.y = advance a.y (w / c.H) (out a) := by
    rw [← pb,p,pa,Stage.r,chain]
    simp only [w,advance,inside,div_eq_mul_inv,Prod.mk.injEq]
    constructor <;> ring
  have e := gap_shift m v nz _ shift
  by_contra nt
  have nw : w ≠ 0 := mul_ne_zero (by norm_num) (sub_ne_zero.mpr (Ne.symm nt))
  have hx := C.div
    (C.sub (C.mul (sign_mem C m.sign) v.fixed.d') v.fixed.d)
    (C.mul C.three (C.sub C.one (sign_mem C n.sign))) nw
  apply ratio v.slice.exitA v.slice.up sq v.slice.ua chain next nn hx
  rw [e]
  have nh := n.va.hH
  change a.Z = (w / c.H * a.Z) / w * c.H
  field_simp

#print axioms frozenSquares
#print axioms ratio
#print axioms signed
#print axioms recover
#print axioms nextSign
end Wedge.Impact
