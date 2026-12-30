import MixedAction

/-! Explicit fields for testing the off-axis radical obstruction. At
most four phase coordinates are needed, since a moving face is rational
in its phase and its fixed squared magnitude. -/
noncomputable section
namespace Wedge.Mixed
open Wedge.Cover Wedge.Flow Wedge.Graph Wedge.LastAxis Wedge.Angular Wedge.Terminal
open Wedge.OpticalDescent Wedge.Radicals Wedge.Ordered Wedge.Impact Wedge.Spatial
local notation "Diff" => Wedge.EulerExponents.Derivation
set_option maxHeartbeats 2400000
set_option maxRecDepth 4500
variable {L : Type} [Field L]

def span (δ : Diff L) (S : Set L) : Base L :=
  constants (IntermediateField.adjoin (constantsOf δ) S).val.toRingHom

def upperSet (I : L) (X Y : Tick L) : Set L :=
  {phase I X.c.u,phase I Y.a.u,phase I Y.b.u,phase I Y.c.u,Y.a.Z,Y.b.H,Y.b.Z}

def lowerSet (I : L) (X Y : Tick L) : Set L :=
  {phase I X.b.u,phase I Y.a.u,phase I Y.b.u}

def Upper (δ : Diff L) (I : L) (X Y : Tick L) : Prop :=
  (δ.D (phase I Y.a.u) ≠ 0 ∨ δ.D (phase I Y.b.u) ≠ 0) →
  ¬ (span δ (upperSet I X Y)).mem Y.c.H ∧
  ¬ (span δ (insert Y.c.H (upperSet I X Y))).mem (exit Y.c)

def Lower (δ : Diff L) (I : L) (X Y : Tick L) : Prop :=
  δ.D (phase I Y.a.u) ≠ 0 →
  ¬ (span δ (lowerSet I X Y)).mem (exit Y.a) ∧
  ¬ (span δ (insert Y.b.H (insert Y.a.Z (lowerSet I X Y)))).mem (exit Y.b)

structure Towers (δ : Fin 3 → Diff L) (I : L) (X Y : Tick L) : Prop where
  upper : Upper (δ 2) I X Y
  lower : Lower (δ 1) I X Y

variable {δ : Diff L} {I : L} {X Y : Tick L} {S T : Set L}

theorem member {x : L} (h : x ∈ S) : (span δ S).mem x :=
  ⟨⟨x,IntermediateField.subset_adjoin (constantsOf δ) S h⟩,rfl⟩

theorem grow (h : S ⊆ T) {x : L} (v : (span δ S).mem x) :
    (span δ T).mem x := by
  obtain ⟨y,hy⟩ := v
  have k : IntermediateField.adjoin (constantsOf δ) S ≤
      IntermediateField.adjoin (constantsOf δ) T := by
    apply IntermediateField.adjoin.mono
    exact h
  exact ⟨⟨y.val,k y.property⟩,hy⟩

theorem growVec (h : S ⊆ T) {x : L × L} (v : (span δ S).vec x) :
    (span δ T).vec x := ⟨grow h v.1,grow h v.2⟩

theorem extend {x : L} (v : (frozen δ).mem x) : (span δ S).mem x := by
  obtain ⟨y,rfl⟩ := v
  exact ⟨algebraMap (constantsOf δ) (IntermediateField.adjoin (constantsOf δ) S) y,rfl⟩

theorem extendVec {v : L × L} (h : (frozen δ).vec v) : (span δ S).vec v :=
  ⟨extend h.1,extend h.2⟩

theorem extendFixed {a : Stage L} (h : Fixed (frozen δ) a) : Fixed (span δ S) a :=
  ⟨extendVec h.p,extendVec h.q,extend h.H,extend h.d⟩

theorem stageOutput {F : Base L} {a : Stage L}
    (f : Fixed F a) (s : StageFacts a) (u : F.vec a.u) (z : F.mem a.Z) :
    F.vec (out a) ∧ F.vec a.y := by
  have q' : F.vec (out a) := F.advance_mem f.q (F.sub f.H z) u
  have r := F.inside_mem f.q f.H s.valid.hH
  have v : F.vec a.c := F.advance_mem f.p (F.add F.three f.d) r
  have den := F.sub F.one (F.dot_mem u r)
  have travel : F.mem a.B := F.div (F.sub f.d (F.dot_mem u v)) den s.valid.hden
  have w := F.mul travel (F.sub (F.div f.H z s.valid.hZ) F.one)
  refine ⟨q',?_⟩
  rw [Stage.y,terminal_position _ _ _ _ _ _ _ s.valid.hH s.valid.hZ s.valid.hit s.valid.hden]
  exact F.advance_mem v w ⟨F.add r.1 u.1,F.add r.2 u.2⟩

theorem nonzero {a : Stage L} (g : StageGeneric a) :
    a.u.1 ≠ 0 ∨ a.u.2 ≠ 0 := by
  by_cases h : a.u.1 = 0
  · exact Or.inr (fun k => g.u2 (by simp [dot,h,k]))
  exact Or.inl h

theorem direction_nz {a : Stage L} (g : StageGeneric a) :
    a.w.1 ≠ 0 ∨ a.w.2 ≠ 0 := by
  by_cases h : a.w.1 = 0
  · right
    intro k
    apply g.rq
    simp only [Stage.w,direction] at h k
    unfold dot
    grind
  exact Or.inl h

variable [CharZero L]

theorem Static.in_span (h : Static δ X) (hI : I*I = -1) (j : Fin 3)
    (g : StageGeneric (stage X j)) (incl : phase I (stage X j).u ∈ S) :
    (span δ S).vec (stage X j).u :=
  face_from_phase (extend (i_fixed δ hI)) hI g.u2
    (extend (mem_fixed _ (h.norm j))) (member incl)

#print axioms member
#print axioms grow
#print axioms growVec
#print axioms extend
#print axioms extendVec
#print axioms extendFixed
#print axioms stageOutput
#print axioms nonzero
#print axioms direction_nz
#print axioms Static.in_span
end Wedge.Mixed
