import OrderedRay
import StackTerminal
import GlobalReduction

/-! Geometric rigidity for common power covers. These hypotheses describe
the face motion and the frozen input on each of the three single-angle
slices. They contain no exit-root, harmonic-independence, spatial-tower
or recovery assumption. -/
noncomputable section
namespace Wedge.Cover
open Wedge.Terminal Wedge.Angular Wedge.Ordered Wedge.Graph Wedge.RotorRadical
open Wedge.LastAxis Wedge.Impact Wedge.OpticalDescent Wedge.Spatial
set_option maxHeartbeats 2000000
set_option maxRecDepth 5000

variable {L : Type} [Field L] [CharZero L]

def Earlier (a b c : Stage L) : Prop :=
  ∃ (K : Type) (_ : Field K) (_ : CharZero K) (_ : IsAlgClosed K) (φ : RatFunc K →+* L),
    Nonempty (Turn φ a) ∧ Fixed (frozenBase φ) b ∧
    (rotorBase φ).vec b.u ∧ (frozenBase φ).mem (indexSq c)

def TerminalPair (a b : Stage L) : Prop :=
  ∃ (K : Type) (_ : Field K) (_ : CharZero K) (_ : IsAlgClosed K) (φ : RatFunc K →+* L),
    Nonempty (TerminalTurn φ a b)

structure Rotors (X Y : Tick L) : Prop where
  first : Earlier X.a Y.a X.b
  second : Earlier X.b Y.b X.c
  last : TerminalPair X.c Y.c

theorem sweep {a b c : Stage L} (h : Earlier a b c)
    (fa : StageFacts a) (fb : StageFacts b) (ga : StageGeneric a) : Sweep a b c := by
  obtain ⟨K,fk,ck,ak,φ,⟨t⟩,hb,ub,n⟩ := h
  exact ⟨_,_,t.upstream fa fb ga.q2 hb ub,frozenSquares φ,n⟩

theorem rigidity {X Y : Tick L} (rx : PhysicalTick X) (ry : PhysicalTick Y)
    (r : Rotors X Y) (screen : X.c.y = Y.c.y) :
    OrderedOptics X.a X.b X.c Y.a Y.b Y.c := by
  obtain ⟨K,fk,ck,ak,φ,⟨z⟩⟩ := r.last
  exact recover_three rx ry (sweep r.first rx.fa ry.fa rx.ga)
    (sweep r.second rx.fb ry.fb rx.gb) (z.harmonic rx.fc ry.fc rx.gc ry.gc) screen

variable {K : Type} [Field K] [Algebra ℂ K]
variable {ψ : (ChartPt → ℂ) →ₐ[ℂ] K}

omit [CharZero L] in
theorem embedded_physical (faith : Specialization.Faithful ψ)
    [Algebra (observations ψ) L] (f : (liftField ψ) →ₐ[observations ψ] L) (k : Fin 17) :
    PhysicalTick (liftTick f (lifted ψ k)) := by
  obtain ⟨a,b,c⟩ := embedded_stages f k
  obtain ⟨e,g,h,i⟩ := embedded_generic faith f k
  exact ⟨embedded_stack f k,a,b,c,e,g,h,i⟩

theorem conjugate_rigidity (faith : Specialization.Faithful ψ)
    [Algebra (observations ψ) L] (f g : (liftField ψ) →ₐ[observations ψ] L) (k : Fin 17)
    (rotors : Rotors (liftTick f (lifted ψ k)) (liftTick g (lifted ψ k))) :
    ∀ i, f (value (lifted ψ k) i) = g (value (lifted ψ k) i) := by
  have h := rigidity (embedded_physical faith f k) (embedded_physical faith g k)
    rotors (screen_fixed f g k)
  intro i
  rw [map_value,map_value]
  exact values_eq h i

#print axioms sweep
#print axioms rigidity
#print axioms embedded_physical
#print axioms conjugate_rigidity
end Wedge.Cover
