import MixedFields

/-! When the late axis of X moves, an earlier moving axis of Y would
produce two successive radicals on the Y side of the common screen.
Separating them forces collinearity, excluded on the native graph. -/
noncomputable section
namespace Wedge.Mixed
open Wedge.Cover Wedge.Flow Wedge.Graph Wedge.LastAxis Wedge.Angular Wedge.Terminal
open Wedge.OpticalDescent Wedge.Radicals Wedge.Ordered Wedge.Impact Wedge.Spatial
local notation "Diff" => Wedge.EulerExponents.Derivation
set_option maxHeartbeats 2400000
set_option maxRecDepth 4500
variable {L : Type} [Field L]

variable [CharZero L] {δ : Diff L} {I : L} {X Y : Tick L}

theorem last_inputs (hI : I*I = -1) (rx : PhysicalTick X) (ry : PhysicalTick Y)
    (act : Action δ I X Y 2) :
    SliceData (span δ (upperSet I X Y)) Y.c X.c := by
  let S := upperSet I X Y
  let F := span δ S
  have ua : F.vec Y.a.u := act.second.in_span hI 0 ry.ga (by
    change phase I Y.a.u ∈ upperSet I X Y
    simp [upperSet])
  have ub : F.vec Y.b.u := act.second.in_span hI 1 ry.gb (by
    change phase I Y.b.u ∈ upperSet I X Y
    simp [upperSet])
  have uc : F.vec Y.c.u := act.second.in_span hI 2 ry.gc (by
    change phase I Y.c.u ∈ upperSet I X Y
    simp [upperSet])
  obtain ⟨bq,bp⟩ := stageOutput (F:=F) (extendFixed act.second.initial) ry.fa ua
    (member (by simp [S,upperSet]))
  have b : Fixed F Y.b := ⟨ry.stack.point2.symm ▸ bp,ry.stack.air2.symm ▸ bq,
    member (by simp [S,upperSet]),extend (mem_fixed δ (act.second.length 1))⟩
  obtain ⟨cq,cp⟩ := stageOutput b ry.fb ub (member (by simp [S,upperSet]))
  have x : Fixed F X.c := extendFixed (act.first.last hI rx
    (by simpa only [stage, Matrix.cons_val_zero, Matrix.cons_val_one, if_neg (by decide : (0:Fin 3) ≠ 2)] using act.source 0)
    (by simpa only [stage, Matrix.cons_val_zero, Matrix.cons_val_one, if_neg (by decide : (1:Fin 3) ≠ 2)] using act.source 1))
  have xu : F.vec X.c.u := act.first.in_span hI 2 rx.gc (by
    change phase I X.c.u ∈ upperSet I X Y
    simp [upperSet])
  have xr := F.inside_mem x.q x.H rx.fc.valid.hH
  have cx : F.vec X.c.c := F.advance_mem x.p (F.add F.three x.d) xr
  have wx : F.vec X.c.w := ⟨F.add xr.1 xu.1,F.add xr.2 xu.2⟩
  exact ⟨ry.stack.point3.symm ▸ cp,ry.stack.air3.symm ▸ cq,uc,
    extend (mem_fixed δ (act.second.length 2)),cx,wx⟩

theorem last_still (hI : I*I = -1) (rx : PhysicalTick X) (ry : PhysicalTick Y)
    (screen : X.c.y = Y.c.y) (act : Action δ I X Y 2)
    (tower : Upper δ I X Y) :
    δ.D (phase I Y.a.u) = 0 ∧ δ.D (phase I Y.b.u) = 0 := by
  by_contra h
  have moving : δ.D (phase I Y.a.u) ≠ 0 ∨ δ.D (phase I Y.b.u) ≠ 0 := by
    by_cases e : δ.D (phase I Y.a.u) = 0
    · exact Or.inr (fun z => h ⟨e,z⟩)
    exact Or.inl e
  obtain ⟨nh,ne⟩ := tower moving
  have ext : Extension (span δ (upperSet I X Y))
      (span δ (insert Y.c.H (upperSet I X Y))) Y.c.H :=
    ⟨grow (Set.subset_insert _ _),member (Set.mem_insert _ _)⟩
  exact ry.gc.qu (axisFromTower Y.c X.c _ _ (exit Y.c)
    ry.fc.valid rx.fc.valid (last_inputs hI rx ry act) ext nh ne ry.fc.nd ry.fc.flight
    (direction_nz rx.gc) ry.fc.roots.axial screen.symm)

theorem last_motion (hI : I*I = -1) (rx : PhysicalTick X) (ry : PhysicalTick Y)
    (screen : X.c.y = Y.c.y) (act : Action δ I X Y 2)
    (tower : Upper δ I X Y) :
    ∃ w : Motion X.c Y.c, w.δ = δ := by
  obtain ⟨fa,fb⟩ := last_still hI rx ry screen act tower
  exact act.motion hI (act.first.last hI rx
    (by simpa only [stage, Matrix.cons_val_zero, Matrix.cons_val_one, if_neg (by decide : (0:Fin 3) ≠ 2)] using act.source 0)
    (by simpa only [stage, Matrix.cons_val_zero, Matrix.cons_val_one, if_neg (by decide : (1:Fin 3) ≠ 2)] using act.source 1))
    (act.second.last hI ry fa fb)

#print axioms last_inputs
#print axioms last_still
#print axioms last_motion
end Wedge.Mixed
