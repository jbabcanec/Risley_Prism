import CoverRigidity

/-! Specialization after the optical comparison. The only input about a
pair of generic embeddings is the existence of compatible angular covers.
In particular the sign argument does not assume any tower of glass roots. -/
noncomputable section
namespace Wedge.Cover
open Wedge.Terminal Wedge.Angular Wedge.Ordered Wedge.Graph Wedge.RotorRadical
open Wedge.LastAxis Wedge.Impact Wedge.OpticalDescent Wedge.Spatial
open Wedge.Witness Wedge.Identification Wedge.Readout Wedge.Readout.RealClock
open Wedge.AnalyticOptics Wedge.Specialization Wedge.GlobalReduction
set_option maxHeartbeats 2000000
set_option maxRecDepth 5000

variable {K : Type} [Field K] [Algebra ℂ K]

theorem chartZero (ψ : (ChartPt → ℂ) →ₐ[ℂ] K) : CharZero ↥(observations ψ) :=
  ⟨by
    intro m n e
    have eq : (m : ℂ) = (n : ℂ) := by
      apply (algebraMap ℂ (observations ψ)).injective
      rw [map_natCast,map_natCast]
      exact e
    exact Nat.cast_injective (R := ℂ) eq⟩

def Covers (ψ : (ChartPt → ℂ) →ₐ[ℂ] K) : Prop :=
  letI := chartZero ψ
  ∀ f g : (liftField ψ) →ₐ[observations ψ] AlgebraicClosure (observations ψ),
    f ≠ g → ∀ k : Fin 17, k.val < 2 →
    Rotors (liftTick f (lifted ψ k)) (liftTick g (lifted ψ k))

theorem descent {ψ : (ChartPt → ℂ) →ₐ[ℂ] K}
    (faith : Specialization.Faithful ψ) (covers : Covers ψ) :
    ∀ j, image ψ (invariant december scanner) j ∈ observed ψ (output scanner) := by
  have := chartZero ψ
  have : FiniteDimensional (observations ψ) (liftField ψ) :=
    finiteLift (graph_support faith)
  let v (j : Coordinate) := value (lifted ψ (slot j).1) (slot j).2
  have fixed : ∀ f g : (liftField ψ) →ₐ[observations ψ] AlgebraicClosure (observations ψ),
      ∀ j, f (v j) = g (v j) := by
    intro f g j
    by_cases same : f = g
    · rw [same]
    exact conjugate_rigidity faith f g (slot j).1 (covers f g same _ (used_ticks j)) _
  obtain ⟨q,eq⟩ := Descent.from_embeddings (F := ↥(observations ψ)) v fixed
  intro j
  have link : (liftField ψ).val (v j) = image ψ (invariant december scanner) j :=
    (liftedValue ψ (slot j).1 (slot j).2).trans (SensorLink.value_link ψ j)
  rw [← link, ← eq j, (liftField ψ).val.commutes]
  exact (q j).property

theorem identification {ψ : (ChartPt → ℂ) →ₐ[ℂ] K}
    (faith : Specialization.Faithful ψ) (covers : Covers ψ) :
    GenericIdentification := by
  obtain ⟨q,op,den,identifyOn⟩ := specialize_optics allowed_open allowed_connected
    faith scanner december (fun i x hx => output_analytic i x hx.1)
    (fun j x hx => invariant_analytic j x hx.1) (descent faith covers)
  refine ⟨q,op,den,?_⟩
  intro a ha b hb one pa pb same
  exact unpack_injective (identifyOn a ha b (boundary hb one)
    (fun i => (output_analytic i b hb).continuousAt.continuousWithinAt)
    (fun j => (invariant_analytic j b hb).continuousAt.continuousWithinAt)
    pa pb same).1

#print axioms descent
#print axioms identification
end Wedge.Cover
