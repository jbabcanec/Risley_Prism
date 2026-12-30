import SpatialSigns
import StackGeneric

/-! From the terminal angular data and two moving upstream rays to all
three stages in physical order. No glass-radical tower is an input. -/
noncomputable section
namespace Wedge.Impact
open Wedge.Terminal Wedge.Radicals Wedge.Spatial Wedge.LastAxis Wedge.Angular Wedge.Ordered
open Wedge.Graph Wedge.RotorRadical Wedge.RotorAlignment Wedge.OpticalDescent
variable {L : Type} [Field L] [CharZero L]
set_option maxHeartbeats 2000000
set_option maxRecDepth 4000

structure PhysicalTick (X : Tick L) : Prop where
  stack : Stack X.a X.b X.c
  fa : StageFacts X.a
  fb : StageFacts X.b
  fc : StageFacts X.c
  ga : StageGeneric X.a
  gb : StageGeneric X.b
  gc : StageGeneric X.c
  ab : det X.a.u X.b.u ≠ 0

structure Sweep (a b c : Stage L) : Prop where
  existsRay : ∃ C F : Base L, Upstream C F a b ∧ ClosedSquares C ∧ C.mem (indexSq c)

theorem recover_three {A B : Tick L} (ha : PhysicalTick A) (hb : PhysicalTick B)
    (sw1 : Sweep A.a B.a A.b) (sw2 : Sweep A.b B.b A.c)
    {C F : Base L} {R : Harmonics C} {m n : ℤ} {h g d : L × L} {s t N M E G : L}
    (last : HarmonicData C F A.c B.c R m n h g d s t N M E G)
    (same : A.c.y = B.c.y) : OrderedOptics A.a A.b A.c B.a B.b B.c := by
  obtain ⟨_,_,one,sq1,next1⟩ := sw1.existsRay
  obtain ⟨_,_,two,sq2,next2⟩ := sw2.existsRay
  obtain ⟨_,ne,⟨v₃⟩,m₃,τ,ht,he⟩ := identifiedTerminal last (by norm_num) (by norm_num) same
  obtain ⟨_,_,r₁,r₂⟩ := firstTwo ha.stack hb.stack one.slice two.slice ht he
  obtain ⟨v₁⟩ := one.moving
  obtain ⟨v₂⟩ := two.moving
  have s₃ := nextSign r₂.matchStage m₃ two sq2 ha.gb.qu ha.stack.air3
    ha.stack.point3 hb.stack.point3 next2 ha.fc.nn1 v₃ same
  have third := recover m₃ v₃ same s₃
  have ey₂ := ha.stack.point3.symm.trans (third.point.trans hb.stack.point3)
  have s₂ := nextSign r₁.matchStage r₂.matchStage one sq1 ha.ga.qu ha.stack.air2
    ha.stack.point2 hb.stack.point2 next1 ha.fb.nn1 v₂ ey₂
  have second := recover r₂.matchStage v₂ ey₂ s₂
  have ey₁ := ha.stack.point2.symm.trans (second.point.trans hb.stack.point2)
  have gap := ha.stack.spacing.trans (second.length.trans hb.stack.spacing.symm)
  have first := recover r₁.matchStage v₁ ey₁ (by
    apply mul_right_cancel₀ hb.stack.gap
    rw [← (signed r₁.matchStage v₁ ey₁).1,gap,one_mul])
  have g₃ : indexSq A.c = indexSq B.c := by
    have gl := last.left.roots.glass
    have gr := last.right.roots.glass
    unfold indexSq
    grind only
  exact ⟨first,second,third,r₁.glass.symm,r₂.glass.symm,g₃⟩

#print axioms recover_three
end Wedge.Impact
