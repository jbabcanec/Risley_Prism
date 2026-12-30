import SpecScanner
import SpecModel
import WitnessTheorem

/-!
Specialization on the existing native 17-sample chart. Its positive-index
boundary is included by perturbing all coordinates, including the three indices into the strict chart.
The chart extension does not require perturbations to stay within the
hardware prior, only within the open strict transmission domain.
-/
noncomputable section
namespace Wedge.Specialization
open Wedge.AnalyticOptics Wedge.Identification Wedge.Readout Wedge.Readout.RealClock
open Wedge.OpticalDescent Wedge.Witness
open Filter Topology MvPolynomial
set_option maxHeartbeats 1200000

def indicesAtLeastOne (x : Params) : Prop := ∀ i, 1 ≤ ((Record.unpack x).rotor i).glass

theorem boundary {x : Params} (hx : x ∈ domain17) (one : indicesAtLeastOne x) :
    x ∈ closure allowed := by
  let push : ℝ → Params := fun t j => x j + t
  have c : Continuous push := continuous_pi fun _ => continuous_const.add continuous_id
  have eq : push 0 = x := by funext j; exact add_zero _
  have lim : Tendsto push (𝓝[>] 0) (𝓝 x) := by
    have t : Tendsto push (𝓝[>] 0) (𝓝 (push 0)) := c.continuousWithinAt
    rw [eq] at t
    exact t
  have hold : ∀ᶠ t in 𝓝[>] (0 : ℝ), push t ∈ allowed := by
    filter_upwards [lim.eventually (Record.chart17.1.eventually_mem hx),
      self_mem_nhdsWithin] with t h hpos
    refine ⟨h,fun i => ?_⟩
    exact lt_of_le_of_lt (one i) (lt_add_of_pos_right _ (show 0 < t from hpos))
  exact mem_closure_of_tendsto lim hold

theorem unpack_injective : Function.Injective Record.unpack := by
  intro x y e
  exact (packNative_unpack x).symm.trans
    ((congrArg packNative e).trans (packNative_unpack y))

theorem scanner_spot (j : Fin 34) (x : Params) :
    output scanner x j = physicalGraph x (.spot j) := rfl

theorem generic_field :
    ∃ (K : Type) (_ : Field K) (_ : Algebra ℂ K)
      (ψ : (allowed → ℂ) →ₐ[ℂ] K), Faithful ψ :=
  faithful_exists allowed_open allowed_connected
    (by obtain ⟨t,ht⟩ := center_inside.exists; exact ⟨center t,ht⟩)

#print axioms boundary
#print axioms unpack_injective
#print axioms scanner_spot
#print axioms generic_field

/-- Conditional global result on the 20 Hz chart, with index-one and singular
competitors allowed. The geometric input still needed is the realization of
the tick table in a finite extension and its slices for every conjugate pair. -/
theorem native_from_slices {K G : Type} [Field K] [Field G] [Algebra ℂ K]
    {ψ : (allowed → ℂ) →ₐ[ℂ] K} (faith : Faithful ψ)
    [Algebra (observed ψ (output scanner)) G]
    [FiniteDimensional (observed ψ (output scanner)) G]
    (ι : G →ₐ[observed ψ (output scanner)] K)
    (X : Fin 17 → Tick G)
    (link : ∀ j, ι (value (X (slot j).1) (slot j).2) =
      image ψ (invariant december scanner) j)
    (slices : ∀ (f g : G →ₐ[observed ψ (output scanner)]
          AlgebraicClosure (observed ψ (output scanner))), f ≠ g → ∀ k,
      Nonempty (SliceWitness (liftTick f (X k)) (liftTick g (X k)))) :
    ∃ q : MvPolynomial (Fin 34) ℂ,
      let V := {x ∈ allowed | atRecord (output scanner) q x ≠ 0}
      IsOpen V ∧ allowed ⊆ closure V ∧
      ∀ a ∈ V, ∀ b ∈ domain17, indicesAtLeastOne b →
        Physical december (scanner.native a) (scanner.beam a) →
        Admitted december (scanner.native b) (scanner.beam b) →
        Record.trace (Record.clock20 17) a = Record.trace (Record.clock20 17) b →
        a = b := by
  obtain ⟨q,op,den,identifyOn⟩ := from_slices allowed_open allowed_connected
    faith scanner december (fun i x hx => output_analytic i x hx.1)
    (fun j x hx => invariant_analytic j x hx.1) ι X link slices
  refine ⟨q,op,den,?_⟩
  intro a ha b hb one pa pb same
  exact unpack_injective (identifyOn a ha b (boundary hb one)
    (fun i => (output_analytic i b hb).continuousAt.continuousWithinAt)
    (fun j => (invariant_analytic j b hb).continuousAt.continuousWithinAt)
    pa pb same).1

#print axioms native_from_slices
end Wedge.Specialization
end
