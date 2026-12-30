import FlowRigidity

/-! A single Euler direction on the first scanner. We require a rate
law only for the matching label on the second scanner. No relation
between the other two angular velocities is needed. -/
noncomputable section
namespace Wedge.Mixed
open Wedge.Cover Wedge.Flow Wedge.Graph Wedge.LastAxis Wedge.Angular Wedge.Terminal
open Wedge.OpticalDescent Wedge.Radicals Wedge.Ordered Wedge.Impact Wedge.Spatial
local notation "Diff" => Wedge.EulerExponents.Derivation
set_option maxHeartbeats 2200000
set_option maxRecDepth 4000
variable {L : Type} [Field L]

def stage (X : Tick L) : Fin 3 → Stage L := ![X.a,X.b,X.c]

structure Static (δ : Diff L) (X : Tick L) : Prop where
  p1 : δ.D X.a.p.1 = 0
  p2 : δ.D X.a.p.2 = 0
  q1 : δ.D X.a.q.1 = 0
  q2 : δ.D X.a.q.2 = 0
  glass : ∀ i, δ.D (indexSq (stage X i)) = 0
  length : ∀ i, δ.D (stage X i).d = 0
  norm : ∀ i, δ.D (dot (stage X i).u (stage X i).u) = 0

structure Action (δ : Diff L) (I : L) (X Y : Tick L) (j : Fin 3) : Prop where
  first : Static δ X
  second : Static δ Y
  source : ∀ i, δ.D (phase I (stage X i).u) = if i = j then phase I (stage X i).u else 0
  target : ∃ r : L, δ.D r = 0 ∧ δ.D (phase I (stage Y j).u) = r * phase I (stage Y j).u

variable {δ : Diff L} {I : L} {X Y : Tick L} {j : Fin 3}

theorem Action.motion (act : Action δ I X Y j) (hI : I*I = -1)
    (f : Fixed (frozen δ) (stage X j)) (g : Fixed (frozen δ) (stage Y j)) :
    ∃ w : Motion (stage X j) (stage Y j), w.δ = δ := by
  obtain ⟨r,c,t⟩ := act.target
  exact ⟨⟨δ,I,hI,r,f,g,act.first.norm j,act.second.norm j,
    by rw [act.source j,if_pos rfl],t,c⟩,rfl⟩

variable [CharZero L]

theorem i_fixed (δ : Diff L) (hI : I*I = -1) : (frozen δ).mem I := by
  apply mem_fixed
  have e := δ.mul I I
  have n : I ≠ 0 := by
    intro h
    rw [h,zero_mul] at hI
    exact neg_ne_zero.mpr one_ne_zero hI.symm
  rw [hI,← zero_sub,δ.sub,δ.one,δ.zero] at e
  apply mul_left_cancel₀ n
  grind

theorem frozen_sq (δ : Diff L) : SquareClosed (frozen δ) := by
  intro x h
  have e := δ.mul x x
  have z : δ.D (x*x) = 0 := by
    obtain ⟨y,hy⟩ := h
    rw [← hy]
    exact y.property
  rw [z] at e
  apply mem_fixed
  by_cases hx : x = 0
  · rw [hx,δ.zero]
  apply mul_left_cancel₀ hx
  grind

omit [CharZero L] in
theorem freezeH {F : Base L} {a : Stage L} (sq : SquareClosed F)
    (q : F.vec a.q) (n : F.mem (indexSq a)) : F.mem a.H := by
  apply sq
  have d := F.sub n (F.dot_mem q q)
  rwa [indexSq,add_sub_cancel_right] at d

theorem Static.initial (h : Static δ X) : Fixed (frozen δ) X.a := by
  have q : (frozen δ).vec X.a.q := ⟨mem_fixed _ h.q1,mem_fixed _ h.q2⟩
  exact ⟨⟨mem_fixed _ h.p1,mem_fixed _ h.p2⟩,q,
    freezeH (a:=X.a) (frozen_sq δ) q (mem_fixed _ (h.glass 0)),mem_fixed _ (h.length 0)⟩

theorem Static.face (h : Static δ X) (hI : I*I = -1) (j : Fin 3)
    (g : StageGeneric (stage X j)) (still : δ.D (phase I (stage X j).u) = 0) :
    (frozen δ).vec (stage X j).u :=
  face_from_phase (i_fixed δ hI) hI g.u2 (mem_fixed _ (h.norm j)) (mem_fixed _ still)

theorem onward {a b : Stage L} (fixed : Fixed (frozen δ) a) (valid : StageFacts a)
    (u : (frozen δ).vec a.u) (p : b.p = a.y) (q : b.q = out a)
    (glass : δ.D (indexSq b) = 0) (length : δ.D b.d = 0) : Fixed (frozen δ) b := by
  obtain ⟨_,oq,sy⟩ := known_exit (frozen_sq δ) fixed valid u
  rw [← p] at sy
  rw [← q] at oq
  exact ⟨sy,oq,freezeH (frozen_sq δ) oq (mem_fixed _ glass),mem_fixed _ length⟩

theorem Static.middle (h : Static δ X) (hI : I*I = -1) (rx : PhysicalTick X)
    (a : δ.D (phase I X.a.u) = 0) : Fixed (frozen δ) X.b :=
  onward h.initial rx.fa (h.face hI 0 rx.ga a) rx.stack.point2 rx.stack.air2
    (h.glass 1) (h.length 1)

theorem Static.last (h : Static δ X) (hI : I*I = -1) (rx : PhysicalTick X)
    (a : δ.D (phase I X.a.u) = 0) (b : δ.D (phase I X.b.u) = 0) :
    Fixed (frozen δ) X.c :=
  onward (h.middle hI rx a) rx.fb (h.face hI 1 rx.gb b) rx.stack.point3 rx.stack.air3
    (h.glass 2) (h.length 2)

#print axioms Action.motion
#print axioms i_fixed
#print axioms frozen_sq
#print axioms freezeH
#print axioms Static.initial
#print axioms Static.face
#print axioms onward
#print axioms Static.middle
#print axioms Static.last
end Wedge.Mixed
