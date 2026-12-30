import EulerPhase
import StackMoving

/-! Recover the three phase relations in reverse optical order.
Only the terminal stage has the common screen datum. Each angular
recovery supplies the outgoing-direction identity used one stage earlier. -/
noncomputable section
namespace Wedge.Flow
open Wedge.Cover Wedge.Graph Wedge.LastAxis Wedge.Angular Wedge.Terminal
open Wedge.OpticalDescent Wedge.RotorRadical Wedge.Ordered Wedge.Impact
open Wedge.Spatial Wedge.Witness Wedge.Specialization
set_option maxHeartbeats 2600000
set_option maxRecDepth 6000
variable {L : Type} [Field L]

structure Axes (X Y : Tick L) where
  first : Motion X.a Y.a
  second : Motion X.b Y.b
  last : Motion X.c Y.c
  index₂ : first.δ.D (indexSq X.b) = 0
  index₃ : second.δ.D (indexSq X.c) = 0

variable [CharZero L] [IsAlgClosed L]
theorem Motion.dependent {a b : Stage L} (w : Motion a b)
    (fa : StageFacts a) (fb : StageFacts b) (ga : StageGeneric a) (gb : StageGeneric b)
    (same : a.y = b.y ∨ ∃ τ, τ*τ = 1 ∧ out b = scale τ (out a)) :
    w.Algebraic ∧ w.coeff ≠ 0 := by
  have := constant_closed w.δ
  have alg := phase_algebraic (C:=constantsOf w.δ) (mem_fixed _ w.imaginary) w.sq fa fb ga gb
    w.first w.second (mem_fixed _ w.magA) (mem_fixed _ w.magB) same
  have move := phase_moving (C:=constantsOf w.δ) (mem_fixed _ w.imaginary) w.sq fa fb ga gb
    w.first w.second (mem_fixed _ w.magA) (mem_fixed _ w.magB) same (w.moving ga)
  refine ⟨alg,?_⟩
  intro zero
  apply move
  apply mem_fixed
  rw [w.target,zero,zero_mul]

theorem from_axes {X Y : Tick L} (ax : Axes X Y)
    (rx : PhysicalTick X) (ry : PhysicalTick Y) (screen : X.c.y = Y.c.y) :
    Rotors X Y := by
  have last := ax.last.terminal rx.gc ry.gc
    (ax.last.dependent rx.fc ry.fc rx.gc ry.gc (.inl screen))
  refine ⟨?_,?_,last⟩
  all_goals
    obtain ⟨K,fk,ck,ak,φ,⟨v⟩⟩ := last
    obtain ⟨_,_,_,_,τ,ht,agree⟩ := identifiedTerminal
      (v.harmonic rx.fc ry.fc rx.gc ry.gc) (by norm_num) (by norm_num) screen
    have same : out Y.b = scale τ (out X.b) :=
      ry.stack.air3.symm.trans (agree.trans (congrArg (scale τ) rx.stack.air3))
    have step := ax.second.earlier rx.gb ry.gb
      (ax.second.dependent rx.fb ry.fb rx.gb ry.gb (.inr ⟨τ,ht,same⟩)) X.c ax.index₃
  · obtain ⟨_,_,s,_,_⟩ := (sweep step rx.fb ry.fb rx.gb).existsRay
    obtain ⟨_,res⟩ := angularStage s.slice ht same
    have trueFirst : out Y.a = scale τ (out X.a) :=
      ry.stack.air2.symm.trans (res.incident.trans (congrArg (scale τ) rx.stack.air2))
    exact ax.first.earlier rx.ga ry.ga
      (ax.first.dependent rx.fa ry.fa rx.ga ry.ga (.inr ⟨τ,ht,trueFirst⟩)) X.b ax.index₂
  · exact step

theorem optical_rigidity {X Y : Tick L} (ax : Axes X Y)
    (rx : PhysicalTick X) (ry : PhysicalTick Y) (screen : X.c.y = Y.c.y) :
    OrderedOptics X.a X.b X.c Y.a Y.b Y.c :=
  rigidity rx ry (from_axes ax rx ry screen) screen

variable {K : Type} [Field K] [Algebra ℂ K]
def AxisProblem (ψ : (ChartPt → ℂ) →ₐ[ℂ] K) : Prop :=
  ∀ f g : (liftField ψ) →ₐ[observations ψ] AlgebraicClosure (observations ψ),
    f ≠ g → ∀ k : Fin 17, k.val < 2 →
    Nonempty (Axes (liftTick f (lifted ψ k)) (liftTick g (lifted ψ k)))

theorem reference {ψ : (ChartPt → ℂ) →ₐ[ℂ] K}
    (faith : Specialization.Faithful ψ) (solve : AxisProblem ψ) :
    GlobalReduction.GenericIdentification := by
  have := chartZero ψ
  apply identification faith
  intro f g ne k early
  obtain ⟨ax⟩ := solve f g ne k early
  exact from_axes ax (embedded_physical faith f k) (embedded_physical faith g k)
    (screen_fixed f g k)

theorem from_axis_problem
    (solve : ∀ (M : Type) [Field M] [Algebra ℂ M] (ψ : (ChartPt → ℂ) →ₐ[ℂ] M),
      Specialization.Faithful ψ → AxisProblem ψ) :
    GlobalReduction.GenericIdentification := by
  obtain ⟨M,fm,am,ψ,faith⟩ := generic_field
  exact reference faith (solve M ψ faith)

#print axioms Motion.dependent
#print axioms from_axes
#print axioms optical_rigidity
#print axioms reference
#print axioms from_axis_problem
end Wedge.Flow
