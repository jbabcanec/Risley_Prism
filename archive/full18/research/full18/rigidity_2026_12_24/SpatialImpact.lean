import OrderedOptics
import Mathlib.Tactic.Ring
import Mathlib.Tactic.LinearCombination
import Mathlib.Tactic.FieldSimp

/-! A sign in the next stage gives a shift along the outgoing ray.
Since that ray is not rational in the moving angle but both exit
points are, a parallel difference of exit points must vanish. -/
noncomputable section
namespace Wedge.Impact
open Wedge.Terminal Wedge.Radicals Wedge.Spatial Wedge.LastAxis Wedge.Angular Wedge.Ordered
variable {K : Type} [Field K] {a b : Stage K} {s : K} {F C : Base K}
set_option maxHeartbeats 1900000
set_option maxRecDepth 4000

def point (a : Stage K) := advance a.p (3+a.zeta) a.r
def vel (a : Stage K) := inside (out a) a.Z

theorem parallel {v : K × K} (slice : ExitSlice a F) (hv : F.vec v)
    (nz : det a.q a.u ≠ 0) (e : det v (out a) = 0) : v = (0,0) := by
  have hu := F.det_mem hv slice.u
  have eq : det v a.q + a.H * det v a.u + a.Z * (0 - det v a.u) = 0 := by
    simp only [out,advance,det] at e ⊢
    grind only
  obtain ⟨q,u⟩ := F.separate slice.axial
    (F.add (F.det_mem hv slice.q) (F.mul slice.H hu)) (F.sub F.zero hu) eq
  have hu' : det v a.u = 0 := (sub_eq_zero.mp u).symm
  rw [hu',mul_zero,add_zero] at q
  apply Prod.ext <;> apply mul_left_cancel₀ nz <;>
    simp only [det,mul_zero] at q hu' ⊢ <;> grind only

theorem point_mem (va : a.Valid) (hp : F.vec a.p) (hq : F.vec a.q)
    (hh : F.mem a.H) (hu : F.vec a.u) (hd : F.mem a.d) : F.vec (point a) := by
  have hr : F.vec a.r := F.inside_mem hq hh va.hH
  have hc : F.vec a.c := F.advance_mem hp (F.add F.three hd) hr
  have h : F.mem (a.d - a.zeta) := by
    rw [flight_eq a.p a.r a.u a.d a.zeta va.hit va.hden]
    exact F.div (F.sub hd (F.dot_mem hu hc)) (F.sub F.one (F.dot_mem hu hr)) va.hden
  have ht := F.sub hd h
  rw [sub_sub_cancel] at ht
  exact F.advance_mem hp (F.add F.three ht) hr

theorem speed (m : Match a b s) : vel b = scale s (vel a) := by
  have v (x : Stage K) (h : x.Valid) : vel x = advance x.r (x.H/x.Z-1) x.w :=
    Prod.ext (snell_coordinate x.q.1 x.u.1 _ _ h.hH h.hZ)
      (snell_coordinate x.q.2 x.u.2 _ _ h.hH h.hZ)
  rw [v _ m.vb,v _ m.va,m.axial,m.slope,m.line]
  simp only [advance,scale,Prod.mk.injEq]
  grind only

theorem impact_eq (m : Match a b s) (v : Upstream C F a b)
    (nz : det a.q a.u ≠ 0) (k : K) (shift : b.y = advance a.y k (out a)) :
    point a = point b := by
  have up : ∀ {x}, C.mem x → F.mem x := v.slice.up
  have lift : ∀ {x}, C.vec x → F.vec x := fun h => ⟨up h.1,up h.2⟩
  have A := point_mem m.va (lift v.fixed.p) v.slice.exitA.q v.slice.exitA.H
    v.slice.exitA.u (up v.fixed.d)
  have B := point_mem m.vb (lift v.fixed.p') (lift v.slice.frozenB) (up v.slice.glassB)
    v.slice.alternate (up v.fixed.d')
  let d := ( (point a).1-(point b).1, (point a).2-(point b).2 )
  have hv : F.vec d := ⟨F.sub A.1 B.1,F.sub A.2 B.2⟩
  have cross : det (vel a) (out a) = 0 := by
    simp only [vel,inside,det,div_eq_mul_inv]
    ring
  change advance (point b) (b.d-b.zeta) (vel b) =
    advance (advance (point a) (a.d-a.zeta) (vel a)) k (out a) at shift
  rw [speed m] at shift
  have h : det d (out a) = 0 := by
    simp only [d,det,advance,scale,Prod.mk.injEq] at shift cross ⊢
    grind only
  have hh := parallel v.slice.exitA hv nz h
  exact Prod.ext (sub_eq_zero.mp (congrArg Prod.fst hh)) (sub_eq_zero.mp (congrArg Prod.snd hh))

theorem gap_shift (m : Match a b s) (v : Upstream C F a b)
    (nz : det a.q a.u ≠ 0) (k : K) (shift : b.y = advance a.y k (out a)) :
    s*b.d - a.d = k*a.Z := by
  have e := impact_eq m v nz k shift
  have hitA : a.zeta = dot a.u (point a) := m.va.hit
  have hitB : b.zeta = dot b.u (point b) := m.vb.hit
  have hb : s*b.zeta = a.zeta := by
    rw [hitB,← e,m.face,hitA]
    simp only [dot,scale]
    have := m.sign
    grind only
  change advance (point b) (b.d-b.zeta) (vel b) =
    advance (advance (point a) (a.d-a.zeta) (vel a)) k (out a) at shift
  rw [speed m,← e] at shift
  have h : (out a).1 ≠ 0 ∨ (out a).2 ≠ 0 := by
    by_contra! h
    apply nz
    simp only [out,advance,det] at h ⊢
    grind only
  have same : ((s*b.d-a.d)/a.Z-k) = 0 := by
    simp only [advance,vel,inside,scale,Prod.mk.injEq,div_eq_mul_inv] at shift
    rw [div_eq_mul_inv]
    rcases h with h | h
    · apply mul_right_cancel₀ h
      grind only
    · apply mul_right_cancel₀ h
      grind only
  exact (div_eq_iff m.va.hZ).mp (sub_eq_zero.mp same)

#print axioms parallel
#print axioms point_mem
#print axioms speed
#print axioms impact_eq
#print axioms gap_shift
end Wedge.Impact
