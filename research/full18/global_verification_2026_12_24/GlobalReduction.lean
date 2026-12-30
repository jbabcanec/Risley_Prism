import ScreenLink
import SensorLink
import SpecLink

/-! Conditional reduction of generic identification on the reference
chart to the remaining optical slice construction. The field of 34 scalar observations,
the finite lifted extension, the stage data and the correspondence with
the 21 readout coordinates are constructed from the physical graph.
The two ticks used in the readout do not reduce the input to two spots. -/
noncomputable section
namespace Wedge.GlobalReduction
open Wedge.Witness Wedge.Identification Wedge.Readout Wedge.Readout.RealClock
open Wedge.OpticalDescent Wedge.AnalyticOptics Wedge.Specialization
open Wedge.Graph Wedge.SensorLink
set_option maxHeartbeats 2500000
set_option maxRecDepth 4000

variable {K : Type} [Field K] [Algebra ℂ K]

/-- This is the open geometric obligation. No instance is assumed globally.
The target of the embeddings contains the full seventeen-spot field. -/
def OpticalSlices (ψ : (ChartPt → ℂ) →ₐ[ℂ] K) : Prop :=
  ∀ f g : (liftField ψ) →ₐ[observations ψ] AlgebraicClosure (observations ψ),
    f ≠ g →
    (∀ j, (liftTick f (lifted ψ j)).c.y = (liftTick g (lifted ψ j)).c.y) →
    ∀ k : Fin 17, k.val < 2 →
      Nonempty (SliceWitness (liftTick f (lifted ψ k)) (liftTick g (lifted ψ k)))

theorem used_ticks (j : Coordinate) : (slot j).1.val < 2 := by
  cases j <;> simp [slot]

theorem readout_descent {ψ : (ChartPt → ℂ) →ₐ[ℂ] K}
    (faith : Specialization.Faithful ψ) (slices : OpticalSlices ψ) :
    ∀ j, image ψ (invariant december scanner) j ∈ observed ψ (output scanner) := by
  have : CharZero ↥(observations ψ) :=
    ⟨by
      intro m n e
      have eq : (m : ℂ) = (n : ℂ) := by
        apply (algebraMap ℂ (observations ψ)).injective
        rw [map_natCast,map_natCast]
        exact e
      exact Nat.cast_injective (R := ℂ) eq⟩
  have : FiniteDimensional (observations ψ) (liftField ψ) :=
    finiteLift (graph_support faith)
  let v (j : Coordinate) := value (lifted ψ (slot j).1) (slot j).2
  have fixed : ∀ f g : (liftField ψ) →ₐ[observations ψ] AlgebraicClosure (observations ψ),
      ∀ j, f (v j) = g (v j) := by
    intro f g j
    by_cases same : f = g
    · rw [same]
    obtain ⟨w⟩ := slices f g same (screen_fixed f g) _ (used_ticks j)
    unfold v
    rw [map_value, map_value]
    exact values_eq w.equality (slot j).2
  obtain ⟨q,eq⟩ := Descent.from_embeddings (F := ↥(observations ψ)) v fixed
  intro j
  have link : (liftField ψ).val (v j) = image ψ (invariant december scanner) j :=
    (liftedValue ψ (slot j).1 (slot j).2).trans (value_link ψ j)
  rw [← link, ← eq j, (liftField ψ).val.commutes]
  exact (q j).property

def GenericIdentification : Prop :=
  ∃ q : MvPolynomial (Fin 34) ℂ,
    let V := {x ∈ allowed | atRecord (output scanner) q x ≠ 0}
    IsOpen V ∧ allowed ⊆ closure V ∧
    ∀ a ∈ V, ∀ b ∈ domain17, indicesAtLeastOne b →
      Physical december (scanner.native a) (scanner.beam a) →
      Admitted december (scanner.native b) (scanner.beam b) →
      Record.trace (Record.clock20 17) a = Record.trace (Record.clock20 17) b →
      a = b

theorem from_optical_slices {ψ : (ChartPt → ℂ) →ₐ[ℂ] K}
    (faith : Specialization.Faithful ψ) (slices : OpticalSlices ψ) :
    GenericIdentification := by
  obtain ⟨q,op,den,identifyOn⟩ := specialize_optics allowed_open allowed_connected
    faith scanner december (fun i x hx => output_analytic i x hx.1)
    (fun j x hx => invariant_analytic j x hx.1) (readout_descent faith slices)
  refine ⟨q,op,den,?_⟩
  intro a ha b hb one pa pb same
  exact unpack_injective (identifyOn a ha b (boundary hb one)
    (fun i => (output_analytic i b hb).continuousAt.continuousWithinAt)
    (fun j => (invariant_analytic j b hb).continuousAt.continuousWithinAt)
    pa pb same).1

theorem remaining_implication
    (geometric : ∀ (L : Type) [Field L] [Algebra ℂ L]
      (ψ : (ChartPt → ℂ) →ₐ[ℂ] L), Specialization.Faithful ψ → OpticalSlices ψ) :
    GenericIdentification := by
  obtain ⟨L,fl,al,ψ,faith⟩ := generic_field
  exact from_optical_slices faith (geometric L ψ faith)

#print axioms used_ticks
#print axioms readout_descent
#print axioms from_optical_slices
#print axioms remaining_implication
end Wedge.GlobalReduction

