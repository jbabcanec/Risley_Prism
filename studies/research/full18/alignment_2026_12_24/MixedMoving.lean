import MixedFresh
import MixedQuadratic

/-! Motion of either early face forces a variable transverse norm
incident on the final face. -/
noncomputable section
namespace Wedge.Mixed
open Wedge.Cover Wedge.Flow Wedge.Graph Wedge.LastAxis Wedge.Angular Wedge.Terminal
open Wedge.OpticalDescent Wedge.Radicals Wedge.Ordered Wedge.Impact Wedge.Spatial
local notation "Diff" => Wedge.EulerExponents.Derivation
set_option maxHeartbeats 2400000
set_option maxRecDepth 4500
variable {L : Type} [Field L]

open Wedge.RotorRadical
variable [CharZero L] [IsAlgClosed L] {δ : Diff L} {I : L} {X Y : Tick L}

theorem axis_variable (hI : I*I = -1) (rx : PhysicalTick X) (ry : PhysicalTick Y)
    (act : Block δ I X Y 2) (fresh : Fresh Y.a (indexSq Y.b)) (nv : dot Y.b.u Y.b.u ≠ 1)
    (moving : δ.D (phase I Y.a.u) ≠ 0 ∨ δ.D (phase I Y.b.u) ≠ 0) :
    ¬ (frozen δ).mem Y.b.Z := by
  let : IsAlgClosed (constantsOf δ) := constant_closed δ
  obtain ⟨r,rr,da⟩ := act.velocity hI rx.gc 0 ry.ga
  obtain ⟨s,rs,db⟩ := act.velocity hI rx.gc 1 ry.gb
  have dx : δ.D (phase I X.c.u) = phase I X.c.u := (act.source 2).trans (if_pos rfl)
  intro z
  by_cases still : δ.D (phase I Y.a.u) = 0
  · have b := act.second.middle hI ry still
    obtain ⟨φ,e,⟨t⟩,_⟩ := first_cover hI b (act.second.norm 1) ry.gb
      (moving.resolve_left (not_not.mpr still)) dx rs rr db da
    apply (t.irrational ry.fb ry.gb.q2).2.axial
    exact frozenEmbedding φ _ (by rw [frozen_eq,e]; exact z)
  obtain ⟨φ,e,⟨t⟩,_,_,ub⟩ := first_cover hI act.second.initial (act.second.norm 0)
    ry.ga still dx rr rs da db
  let F := rotorBase φ
  let C := frozenBase φ
  have base : C = frozen δ := by unfold C; rw [frozen_eq,e]
  have v : C.mem (dot Y.b.u Y.b.u) := by rw [base]; exact mem_fixed δ (act.second.norm 1)
  have w : C.mem (dot Y.a.u Y.a.u) := by rw [base]; exact mem_fixed δ (act.second.norm 0)
  have n : C.mem (indexSq Y.b) := by rw [base]; exact mem_fixed δ (act.second.glass 1)
  have ci : C.mem I := by rw [base]; exact i_fixed δ hI
  have cz : C.mem Y.b.Z := by rw [base]; exact z
  obtain ⟨irr,sl⟩ := t.irrational ry.fa ry.ga.q2
  have p : F.mem Y.a.P := F.sub sl.H (F.dot_mem sl.u sl.q)
  have d : F.mem Y.a.D := F.add F.one (F.dot_mem sl.u sl.u)
  have sq : F.mem (exit Y.a * exit Y.a) := by
    unfold exit
    rw [ry.fa.roots.exitRoot]
    exact F.sub (F.mul p p) (F.mul d (F.sub (frozenEmbedding φ _ t.fixed.index) F.one))
  let G := quadratic F (exit Y.a) sq irr
  have up {x : L} (h : C.mem x) : G.mem x := Quad.base (frozenEmbedding φ _ h)
  have u : G.vec Y.b.u := face_from_phase (up ci) hI ry.gb.u2 (up v) (Quad.base ub)
  have k : G.mem (Y.a.H-Y.a.Z) := by
    have eq : (Y.a.P - exit Y.a)/Y.a.D = Y.a.H-Y.a.Z := by
      rw [exit,sub_sub_cancel,mul_div_cancel_left₀ _ ry.fa.nd]
    rw [← eq]
    exact G.div (G.sub (Quad.base p) (Quad.root _ _)) (Quad.base d) ry.fa.nd
  have q : G.vec Y.b.q := by
    rw [ry.stack.air2]
    exact G.advance_mem ⟨Quad.base sl.q.1,Quad.base sl.q.2⟩ k
      ⟨Quad.base sl.u.1,Quad.base sl.u.2⟩
  have nq : ¬ G.mem Y.b.H := glass_outside t ry.fa ry.fb ry.ga.q2 ry.stack.air2 w n fresh
  have cq := constant_axial v n cz up q u nq ry.fb.unit nv
  have zz : C.mem (Y.a.Z*Y.a.Z) := by
    have eq : Y.a.Z*Y.a.Z = 1-dot Y.b.q Y.b.q := by
      rw [ry.stack.air2]
      exact eq_sub_of_add_eq' ry.fa.unit
    rw [eq]
    exact C.sub C.one cq
  apply sl.axial
  apply frozenEmbedding φ
  change C.mem Y.a.Z
  rw [base] at zz ⊢
  exact frozen_sq δ _ zz

theorem norm_variable (hI : I*I = -1) (rx : PhysicalTick X) (ry : PhysicalTick Y)
    (act : Block δ I X Y 2) (fresh : Fresh Y.a (indexSq Y.b)) (nv : dot Y.b.u Y.b.u ≠ 1)
    (moving : δ.D (phase I Y.a.u) ≠ 0 ∨ δ.D (phase I Y.b.u) ≠ 0) :
    Transcendental (constantsOf δ) (dot Y.c.q Y.c.q) := by
  let : IsAlgClosed (constantsOf δ) := constant_closed δ
  intro a
  apply axis_variable hI rx ry act fresh nv moving
  apply frozen_sq δ
  have eq : Y.b.Z*Y.b.Z = 1-dot Y.c.q Y.c.q := by
    rw [ry.stack.air3]
    exact eq_sub_of_add_eq' ry.fb.unit
  rw [eq]
  exact (frozen δ).sub (frozen δ).one (constant_of_algebraic a)

#print axioms axis_variable
#print axioms norm_variable
end Wedge.Mixed
