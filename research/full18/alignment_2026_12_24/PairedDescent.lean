import PairedExtension
import Seventeen

/-! Descent of the ordered readout from comparison of faithful charts.
All 21 coordinates use only the first two reconstructed ticks, while
comparison uses the full field of observed positions. -/
noncomputable section
namespace Wedge.Paired
open Wedge.Graph Wedge.OpticalDescent Wedge.Witness Wedge.Identification
open Wedge.Readout Wedge.Readout.RealClock Wedge.AnalyticOptics Wedge.Specialization
open Wedge.GlobalReduction Wedge.Tangent
set_option maxHeartbeats 2400000
set_option maxRecDepth 5000

theorem descent {K : Type} [Field K] [Algebra ℂ K] {ψ : ChartMap K}
    (faith : Specialization.Faithful ψ) (cmp : Comparison) :
    ∀ j, image ψ (invariant december scanner) j ∈ observed ψ (output scanner) := by
  have := Cover.chartZero ψ
  have : FiniteDimensional (observations ψ) (liftField ψ) :=
    finiteLift (graph_support faith)
  let v (j : Coordinate) := value (lifted ψ (slot j).1) (slot j).2
  have fixed : ∀ f g : (liftField ψ) →ₐ[observations ψ] AlgebraicClosure (observations ψ),
      ∀ j, f (v j) = g (v j) :=
    fun f g j => fixed_embeddings cmp faith f g (slot j).1 (used_ticks j) (slot j).2
  obtain ⟨q,eq⟩ := Descent.from_embeddings (F := ↥(observations ψ)) v fixed
  intro j
  have link : (liftField ψ).val (v j) = image ψ (invariant december scanner) j :=
    (liftedValue ψ (slot j).1 (slot j).2).trans (SensorLink.value_link ψ j)
  rw [← link, ← eq j, (liftField ψ).val.commutes]
  exact (q j).property

theorem reference (cmp : Comparison) (C : Chart ℝ)
    (same : invariant C scanner = invariant december scanner) :
    ∃ q : MvPolynomial (Fin 34) ℂ,
      let V := {x ∈ allowed | atRecord (Specialization.output scanner) q x ≠ 0}
      IsOpen V ∧ allowed ⊆ closure V ∧
      ∀ a ∈ V, ∀ b ∈ domain17, indicesAtLeastOne b →
        Physical C (scanner.native a) (scanner.beam a) →
        Admitted C (scanner.native b) (scanner.beam b) →
        Record.trace (Record.clock20 17) a = Record.trace (Record.clock20 17) b → a = b := by
  obtain ⟨M,fm,am,ψ,faith⟩ := generic_field
  have an (j : Coordinate) : AnalyticOnNhd ℝ (fun x => invariant C scanner x j) domain17 := by
    rw [same]
    exact invariant_analytic j
  have d : ∀ j, image ψ (invariant C scanner) j ∈ observed ψ (output scanner) := by
    rw [same]
    exact descent faith cmp
  obtain ⟨q,op,den,identifyOn⟩ := specialize_optics allowed_open allowed_connected
    faith scanner C (fun i x hx => output_analytic i x hx.1)
    (fun j x hx => an j x hx.1) d
  refine ⟨q,op,den,?_⟩
  intro a ha b hb one pa pb same
  exact unpack_injective (identifyOn a ha b (boundary hb one)
    (fun i => (output_analytic i b hb).continuousAt.continuousWithinAt)
    (fun j => (an j b hb).continuousAt.continuousWithinAt)
    pa pb same).1

theorem identification (cmp : Comparison) : GenericIdentification :=
  reference cmp december rfl

theorem wide_reference (cmp : Comparison) :
    ∃ q : MvPolynomial (Fin 34) ℂ,
      let V := {x ∈ allowed | atRecord (Specialization.output scanner) q x ≠ 0}
      IsOpen V ∧ allowed ⊆ closure V ∧
      ∀ a ∈ V, ∀ b ∈ domain17, indicesAtLeastOne b →
        Physical Flow.wide (scanner.native a) (scanner.beam a) →
        Admitted Flow.wide (scanner.native b) (scanner.beam b) →
        Record.trace (Record.clock20 17) a = Record.trace (Record.clock20 17) b → a = b :=
  reference cmp Flow.wide rfl

#print axioms descent
#print axioms reference
#print axioms identification
#print axioms wide_reference
end Wedge.Paired
