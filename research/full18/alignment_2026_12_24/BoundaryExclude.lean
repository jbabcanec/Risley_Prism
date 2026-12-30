import BoundaryGate

/-! A product of three observation polynomials excludes all
unit-index and zero-wedge boundary points, including singular ones. -/
noncomputable section
namespace Wedge.Boundary
open Wedge.Graph Wedge.OpticalDescent Wedge.Witness Wedge.Identification
open Wedge.Readout Wedge.Readout.RealClock Wedge.AnalyticOptics Wedge.Specialization
open Wedge.Tangent Wedge.Terminal Wedge.Angular Filter Topology
set_option maxHeartbeats 2300000
set_option maxRecDepth 5200
variable {K : Type} [Field K] [Algebra ℂ K] {ψ : ChartMap K}

open MvPolynomial

theorem factor (h : Specialization.Faithful ψ) (i : Fin 3) :
    ∃ p : MvPolynomial (Fin 34) ℂ,
      aeval (image ψ (Specialization.output scanner)) p ≠ 0 ∧
      ∀ x ∈ domain17, indicesAtLeastOne x →
        atRecord (Specialization.output scanner) p x ≠ 0 → active i x ≠ 0 := by
  let y := Specialization.output scanner
  obtain ⟨p,q,nq,eq⟩ := present (v:=image ψ y) (active_observed h i)
  have nz : aeval (image ψ y) p ≠ 0 := by
    rw [eq]
    exact mul_ne_zero nq (active_nonzero h i)
  let f := fun x => atRecord y p x - atRecord y q x * active i x
  have ana : AnalyticOnNhd ℝ f domain17 :=
    (analytic_eval output_analytic p).sub
      ((analytic_eval output_analytic q).mul (active_analytic i))
  have hz : ψ (restrict allowed f) = 0 := by
    change ψ (restrict allowed (atRecord y p) -
      restrict allowed (atRecord y q) * restrict allowed (active i)) = 0
    rw [map_sub,map_mul,image_eval,image_eval,eq,sub_self]
  have id := h f (fun x hx => ana x hx.1) hz
  refine ⟨p,nz,?_⟩
  intro x hx one value zero
  have : NeBot (𝓝[allowed] x) := mem_closure_iff_nhdsWithin_neBot.mp (boundary hx one)
  have e : f x = 0 := by
    apply tendsto_nhds_unique_of_eventuallyEq
      ((ana x hx).continuousAt.continuousWithinAt (s := allowed)) (tendsto_const_nhds (x := (0:ℂ)))
    filter_upwards [self_mem_nhdsWithin] with u hu
    exact id u hu
  unfold f at e
  rw [zero,mul_zero,sub_zero] at e
  exact value e

theorem exclude :
    ∃ q : MvPolynomial (Fin 34) ℂ,
      (∃ z ∈ allowed, atRecord (Specialization.output scanner) q z ≠ 0) ∧
      ∀ x ∈ domain17, indicesAtLeastOne x →
        atRecord (Specialization.output scanner) q x ≠ 0 →
        (∀ i, 1 < ((Record.unpack x).rotor i).glass) ∧
        (∀ i, ((Record.unpack x).rotor i).wedge ≠ 0) := by
  classical
  obtain ⟨G,hg,ag,φ,h⟩ := generic_field
  choose p nz step using factor h
  let q := ∏ i, p i
  let y := Specialization.output scanner
  have nq : aeval (image φ y) q ≠ 0 := by
    unfold q
    rw [map_prod]
    exact Finset.prod_ne_zero_iff.mpr (fun i _ => nz i)
  refine ⟨q,?_,?_⟩
  · by_contra bad
    apply nq
    rw [← image_eval]
    have eq : restrict allowed (atRecord y q) = 0 := by
      funext u
      exact Classical.byContradiction (fun v => bad ⟨u.val,u.property,v⟩)
    rw [eq,map_zero]
  intro x hx one ne
  have all (i : Fin 3) : active i x ≠ 0 := by
    apply step i x hx one
    unfold atRecord q at ne
    rw [map_prod] at ne
    exact Finset.prod_ne_zero_iff.mp ne i (Finset.mem_univ i)
  exact ⟨fun i => active_glass one i (all i),fun i => active_wedge i (all i)⟩

#print axioms factor
#print axioms exclude
end Wedge.Boundary
