import CoverModes
import StackStage

/-! A frozen incident ray and an ordinary power of the common parameter
give an actual simple moving line on the transmitted Snell stack. -/
noncomputable section
namespace Wedge.Cover
open Wedge.Terminal Wedge.RotorAlignment Wedge.RotorRadical Wedge.Radicals
open Wedge.LastAxis Wedge.Angular Wedge.Spatial Wedge.Ordered Wedge.Graph
set_option maxHeartbeats 2500000
set_option maxRecDepth 5000

variable {K L : Type} [Field K] [Field L]
def exit (a : Stage L) := a.P - a.D * (a.H - a.Z)

structure Fixed (C : Base L) (a : Stage L) : Prop where
  p : C.vec a.p
  q : C.vec a.q
  H : C.mem a.H
  d : C.mem a.d

theorem Fixed.index {C : Base L} {a : Stage L} (h : Fixed C a) : C.mem (indexSq a) :=
  C.add (C.mul h.H h.H) (C.dot_mem h.q h.q)

variable [CharZero L]
structure Turn (φ : RatFunc K →+* L) (a : Stage L) where
  i : K
  hi : i*i = -1
  m : ℕ
  pos : 0 < m
  s : K
  nz : s ≠ 0
  face : a.u = scale (emb φ s) ((system φ i hi).f m)
  fixed : Fixed (frozenBase φ) a

namespace Turn
variable {φ : RatFunc K →+* L} {a b : Stage L} (T : Turn φ a)

theorem independent : RotorIndependent (frozenBase φ) ((system φ T.i T.hi).f T.m) :=
  rotorIndependent _ _ (by exact_mod_cast T.pos.ne')

include T in
theorem varies : ¬ (frozenBase φ).mem a.u.1 := by
  intro h
  rw [T.face] at h
  have hs : (frozenBase φ).mem (emb φ T.s) := ⟨T.s,rfl⟩
  have n : emb φ T.s ≠ 0 := (map_ne_zero _).mpr T.nz
  have eq : (0-a.u.1) + emb φ T.s * ((system φ T.i T.hi).f T.m).1 +
      0 * ((system φ T.i T.hi).f T.m).2 = 0 := by rw [T.face]; simp [scale]
  rw [T.face] at eq
  exact n (T.independent ((frozenBase φ).sub (frozenBase φ).zero h) hs
    (frozenBase φ).zero eq).2.1

variable [CharZero K] [IsAlgClosed K]

include T in
theorem irrational (facts : StageFacts a) (inc : dot a.q a.q ≠ 0) :
    ¬ (rotorBase φ).mem (exit a) ∧ ExitSlice a (rotorBase φ) := by
  obtain ⟨⟨x,hx⟩,⟨y,hy⟩⟩ := T.fixed.q
  obtain ⟨G,hg⟩ := T.fixed.index
  obtain ⟨H,hh⟩ := T.fixed.H
  have hp : 4*(T.s/2)*(T.s/2) ≠ 0 := by
    have n := T.nz
    exact mul_ne_zero (mul_ne_zero (by norm_num) (div_ne_zero n (by norm_num)))
      (div_ne_zero n (by norm_num))
  have hu : a.u = (φ (realMode (T.s/2) (T.s/2) T.m),φ (imagMode (T.s/2) (T.s/2) T.i T.m)) := by
    rw [T.face]
    apply Prod.ext <;>
      simp only [scale,system,wave,emb,RingHom.comp_apply,realMode,imagMode,
        map_add,map_mul,map_sub,map_div₀,map_ofNat,map_pow,zpow_natCast,zpow_neg] <;>
      ring
  have nq : x*x+y*y ≠ 0 := by
    intro h
    apply inc
    change a.q.1*a.q.1+a.q.2*a.q.2 = 0
    rw [← hx,← hy]
    have hh' := congrArg (emb φ) h
    simp only [map_add,map_mul,map_zero] at hh'
    exact hh'
  have nh : H ≠ 0 := by
    intro e
    exact facts.valid.hH (hh.symm.trans (by rw [e,map_zero,map_zero]))
  have ng : G-1 ≠ 0 := by
    intro e
    apply facts.nn1
    rw [← hg,sub_eq_zero.mp e,map_one,map_one,sub_self]
  have nd : 1+4*(T.s/2)*(T.s/2) ≠ 0 := by
    intro e
    apply facts.nd
    rw [Stage.D,hu,dot,← map_mul,← map_mul,← map_add,modeNorm _ _ _ _ T.hi]
    have v := congrArg (emb φ) e
    simp only [map_add,map_one,map_zero,emb,RingHom.comp_apply] at v
    exact v
  exact fixedInput facts.roots φ T.pos T.hi hp nq nh ng nd
    (Prod.ext hx.symm hy.symm) hu hh.symm hg.symm

include T in
theorem upstream (fa : StageFacts a) (fb : StageFacts b) (inc : dot a.q a.q ≠ 0)
    (hb : Fixed (frozenBase φ) b) (other : (rotorBase φ).vec b.u) :
    Upstream (frozenBase φ) (rotorBase φ) a b := by
  exact ⟨⟨fun {_} => frozenEmbedding φ _,fa.valid,fb.valid,fa.unit,fb.unit,
      (T.irrational fa inc).2,T.fixed.q,hb.q,T.fixed.H,hb.H,other,Or.inl T.varies⟩,
    ⟨T.fixed.p,hb.p,T.fixed.d,hb.d⟩,
    ⟨_,_,T.face,⟨T.s,rfl⟩,(map_ne_zero _).mpr T.nz,T.independent⟩⟩

#print axioms independent
#print axioms varies
#print axioms irrational
#print axioms upstream
end Turn
end Wedge.Cover
