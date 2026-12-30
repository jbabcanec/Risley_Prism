import MixedFields

/-! If Y's first face moves on X's middle-axis experiment, separating
the two Y exit radicals would force Y's first two faces to be parallel. -/
noncomputable section
namespace Wedge.Mixed
open Wedge.Cover Wedge.Flow Wedge.Graph Wedge.LastAxis Wedge.Angular Wedge.Terminal
open Wedge.OpticalDescent Wedge.Radicals Wedge.Ordered Wedge.Impact Wedge.Spatial
local notation "Diff" => Wedge.EulerExponents.Derivation
set_option maxHeartbeats 2400000
set_option maxRecDepth 4500
variable {L : Type} [Field L]

variable [CharZero L] {δ : Diff L} {I : L} {X Y : Tick L}

theorem middle_still (hI : I*I = -1) (rx : PhysicalTick X) (ry : PhysicalTick Y)
    {τ : L} (ht : τ*τ = 1) (same : out Y.b = scale τ (out X.b))
    (act : Action δ I X Y 1) (tower : Lower δ I X Y) :
    δ.D (phase I Y.a.u) = 0 := by
  by_contra moving
  obtain ⟨e₁,e₂⟩ := tower moving
  let S := lowerSet I X Y
  let T := insert Y.b.H (insert Y.a.Z S)
  let F := span δ S
  let G := span δ T
  have sub : S ⊆ T :=
    (Set.subset_insert _ _).trans (Set.subset_insert _ _)
  have a : Fixed F Y.a := extendFixed act.second.initial
  have u : F.vec Y.a.u := act.second.in_span hI 0 ry.ga (by
    change phase I Y.a.u ∈ lowerSet I X Y
    simp [lowerSet])
  have v : F.vec Y.b.u := act.second.in_span hI 1 ry.gb (by
    change phase I Y.b.u ∈ lowerSet I X Y
    simp [lowerSet])
  have x : F.vec X.b.u := act.first.in_span hI 1 rx.gb (by
    change phase I X.b.u ∈ lowerSet I X Y
    simp [lowerSet])
  have w : Fixed F X.b := extendFixed (act.first.middle hI rx
    (by simpa only [stage, Matrix.cons_val_zero, Matrix.cons_val_one, if_neg (by decide : (0:Fin 3) ≠ 1)] using act.source 0))
  have oq := (stageOutput (F:=G) (extendFixed act.second.initial) ry.fa (growVec sub u)
    (member (by simp [T]))).1
  have q : G.vec Y.b.q := by rw [ry.stack.air2]; exact oq
  have s₁ : ExitSlice Y.a F := ⟨a.q,u,a.H,e₁⟩
  have s₂ : ExitSlice Y.b G := ⟨q,growVec sub v,member (by simp [T]),e₂⟩
  have rev : out X.b = scale τ (out Y.b) := by
    rw [same]
    simp only [scale,← mul_assoc,ht,one_mul]
  exact ry.ab (secondAxis s₁ s₂ w.q v (growVec sub w.q) (growVec sub x)
    (nonzero rx.gb) ht ry.stack.air2 rev)

theorem middle_motion (hI : I*I = -1) (rx : PhysicalTick X) (ry : PhysicalTick Y)
    {τ : L} (ht : τ*τ = 1) (same : out Y.b = scale τ (out X.b))
    (act : Action δ I X Y 1) (tower : Lower δ I X Y) :
    ∃ w : Motion X.b Y.b, w.δ = δ := by
  have fixed := middle_still hI rx ry ht same act tower
  exact act.motion hI (act.first.middle hI rx
    (by simpa only [stage, Matrix.cons_val_zero, Matrix.cons_val_one, if_neg (by decide : (0:Fin 3) ≠ 1)] using act.source 0))
    (act.second.middle hI ry fixed)

#print axioms middle_still
#print axioms middle_motion
end Wedge.Mixed
