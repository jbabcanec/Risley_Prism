import StackGeneric
import CoverRay

/-! Terminal optical data from a common power cover. The normalized
incident vectors, radical and nonzero coefficients are derived from
the physical table, independently of the choice of terminal rotation. -/
noncomputable section
namespace Wedge.Cover
open Wedge.Terminal Wedge.RotorAlignment Wedge.RotorRadical Wedge.Radicals
open Wedge.LastAxis Wedge.Angular Wedge.Spatial Wedge.Ordered Wedge.Graph
open Wedge.StageRecovery Wedge.TerminalQuadratic
set_option maxHeartbeats 2500000
set_option maxRecDepth 5000
variable {K L : Type} [Field K] [Field L]

theorem norm_div (p : L × L) (s : L) :
    dot (inside p s) (inside p s) = dot p p / (s*s) := by
  simp only [dot,inside,div_mul_div_comm,← add_div]

theorem kick_ne {a : Stage L} (fa : StageFacts a) {s : L} (ns : s ≠ 0) :
    kickC (s*s) (dot (inside a.r s) (inside a.r s)) (indexSq a) ≠ 0 := by
  have nh := fa.valid.hH
  have hh : a.H * a.H ≠ 0 := mul_ne_zero nh nh
  have h : 1 + dot a.r a.r = indexSq a / (a.H * a.H) := by
    rw [Stage.r,norm_div,indexSq,add_div,div_self hh]
  have j : 1 - 1 / indexSq a = (indexSq a - 1) / indexSq a := by
    rw [sub_div,div_self fa.nn]
  rw [kickC,norm_div,mul_div_cancel₀ _ (mul_ne_zero ns ns),h,j]
  exact mul_ne_zero (div_ne_zero fa.nn hh) (div_ne_zero fa.nn1 fa.nn)

theorem aligned {C F : Base L} {a : Stage L} {s : L} {e : L × L}
    (up : ∀ x, C.mem x → F.mem x) (fixed : Fixed C a)
    (fa : StageFacts a) (ns : s ≠ 0) (cs : C.mem s) (face : a.u = scale s e) :
    Aligned C F (inside a.r s) e a s (indexSq a) (exit a) := by
  have r : a.r = scale s (inside a.r s) := by
    apply Prod.ext <;> simp only [scale,inside,mul_div_cancel₀ _ ns]
  exact ⟨fa.valid,fa.roots,r,face,cs,fixed.index,
    ⟨up _ fixed.p.1,up _ fixed.p.2⟩,up _ fixed.d,up _ fixed.H,
    ns,fa.nn,fa.nd,kick_ne fa ns⟩

theorem normalized {C : Base L} {a : Stage L} {s : L}
    (fixed : Fixed C a) (fa : StageFacts a) (ga : StageGeneric a)
    (ns : s ≠ 0) (cs : C.mem s) :
    C.vec (inside a.r s) ∧ dot (inside a.r s) (inside a.r s) ≠ 0 ∧
    ((inside a.r s).1 ≠ 0 ∨ (inside a.r s).2 ≠ 0) := by
  have cr : C.vec a.r := C.inside_mem fixed.q fixed.H fa.valid.hH
  have non : dot (inside a.r s) (inside a.r s) ≠ 0 := by
    rw [norm_div,Stage.r,norm_div]
    exact div_ne_zero (div_ne_zero ga.q2 (mul_ne_zero fa.valid.hH fa.valid.hH))
      (mul_ne_zero ns ns)
  refine ⟨C.inside_mem cr cs ns,non,?_⟩
  by_cases hx : (inside a.r s).1 = 0
  · right
    intro hy
    exact non (by simp [dot,hx,hy])
  · exact Or.inl hx

theorem norm_ne_one {a : Stage L} (ga : StageGeneric a) {s : L} {e : L × L}
    (ns : s ≠ 0) (face : a.u = scale s e) (norm : dot e e = 1) :
    dot (inside a.r s) (inside a.r s) ≠ 1 := by
  rw [norm_div]
  intro h
  apply ga.rq
  rw [face,(div_eq_one_iff_eq (mul_ne_zero ns ns)).mp h]
  simp only [scale,dot] at norm ⊢
  linear_combination -(s*s) * norm

variable [CharZero L]
structure TerminalTurn (φ : RatFunc K →+* L) (a b : Stage L) where
  T : Turn φ a
  n : ℤ
  hn : n ≠ 0
  d : L × L
  cd : (frozenBase φ).vec d
  unit : dot d d = 1
  t : L
  ct : (frozenBase φ).mem t
  nt : t ≠ 0
  fixed : Fixed (frozenBase φ) b
  face : b.u = scale t (rot d ((system φ T.i T.hi).f n))

namespace TerminalTurn
variable [CharZero K] [IsAlgClosed K] {φ : RatFunc K →+* L} {a b : Stage L}

theorem harmonic (V : TerminalTurn φ a b)
    (fa : StageFacts a) (fb : StageFacts b) (ga : StageGeneric a) (gb : StageGeneric b) :
    HarmonicData (frozenBase φ) (rotorBase φ) a b (system φ V.T.i V.T.hi)
      V.T.m V.n (inside a.r (emb φ V.T.s)) (inside b.r V.t) V.d
      (emb φ V.T.s) V.t (indexSq a) (indexSq b) (exit a) (exit b) := by
  have ns : emb φ V.T.s ≠ 0 := (map_ne_zero _).mpr V.T.nz
  have cs : (frozenBase φ).mem (emb φ V.T.s) := ⟨V.T.s,rfl⟩
  obtain ⟨ch,h2,nh⟩ := normalized V.T.fixed fa ga ns cs
  obtain ⟨cg,_,ng⟩ := normalized V.fixed fb gb V.nt V.ct
  have d₁ := frozenEmbedding φ _ V.cd.1
  have d₂ := frozenEmbedding φ _ V.cd.2
  have fn := wave_rat φ V.T.i V.T.hi V.n
  exact ⟨frozenEmbedding φ,⟨V.T.fixed.p,V.fixed.p,V.T.fixed.d,V.fixed.d⟩,
    by exact_mod_cast V.T.pos.ne',V.hn,ch,cg,V.cd,V.unit,nh,ng,
    norm_ne_one ga ns V.T.face ((system φ V.T.i V.T.hi).norm V.T.m),
    wave_rat φ V.T.i V.T.hi V.T.m,
    ⟨(rotorBase φ).sub ((rotorBase φ).mul d₁ fn.1) ((rotorBase φ).mul d₂ fn.2),
     (rotorBase φ).add ((rotorBase φ).mul d₂ fn.1) ((rotorBase φ).mul d₁ fn.2)⟩,
    h2,aligned (frozenEmbedding φ) V.T.fixed fa ns cs V.T.face,
    aligned (frozenEmbedding φ) V.fixed fb V.nt V.ct V.face,fa.flight,fb.flight,
    (V.T.irrational fa ga.q2).1⟩
end TerminalTurn

#print axioms norm_div
#print axioms kick_ne
#print axioms aligned
#print axioms normalized
#print axioms norm_ne_one
#print axioms TerminalTurn.harmonic
end Wedge.Cover
