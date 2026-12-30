import TimesWitness
import Mathlib.Topology.MetricSpace.HausdorffDimension

/-! The full record image has Hausdorff dimension eighteen on any
open piece of the admissible chart. Restricting a record to its first
nine samples gives the lower bound. -/
noncomputable section
namespace Wedge.Dimension
open Set Filter Topology Wedge.AnalyticOptics Wedge.AnalyticOptics.Record
open Wedge.Sampling Wedge.Arbitrary Wedge.Fold
set_option maxHeartbeats 1800000
set_option maxRecDepth 4500

theorem analytic_image {E F : Type} [NormedAddCommGroup E] [NormedSpace ℝ E]
    [SecondCountableTopology E] [NormedAddCommGroup F] [NormedSpace ℝ F]
    [CompleteSpace F] {f : E → F} {S : Set E} (a : AnalyticOnNhd ℝ f S) :
    dimH (f '' S) ≤ dimH S := by
  apply dimH_image_le_of_locally_lipschitzOn
  intro x hx
  obtain ⟨k,U,near,lip⟩ := (a x hx).hasStrictFDerivAt.exists_lipschitzOnWith
  exact ⟨k,U,nhdsWithin_le_nhds near,lip⟩

theorem record_image {m : ℕ} {τ : Fin m → ℝ} {S : Set Parameters}
    (sub : S ⊆ domain τ) : dimH (trace τ '' S) ≤ dimH S :=
  analytic_image fun x hx => (finiteChart τ).2 x (sub hx)

theorem scale_image (c : ℝ) (S : Set Parameters) :
    dimH (Sampling.scale c '' S) ≤ dimH S := by
  apply analytic_image
  intro x _
  have a : ∀ i, AnalyticAt ℝ (fun y : Parameters => y i) x :=
    (analyticAt_pi_iff (f := fun i (y : Parameters) => y i)).mp analyticAt_id
  apply AnalyticAt.pi (f := fun i y => Sampling.scale c y i)
  intro i
  by_cases e : i.val < 3
  · simp only [Sampling.scale,if_pos e]
    exact analyticAt_const.mul (a i)
  · simp only [Sampling.scale,if_neg e]
    exact a i

theorem regular_image {S : Set Parameters} {f : Parameters → Parameters}
    {x : Parameters} (near : S ∈ 𝓝 x) (a : AnalyticAt ℝ f x)
    (inj : Function.Injective (fderiv ℝ f x)) : dimH (f '' S) = 18 := by
  have onto : Function.Surjective (fderiv ℝ f x).toLinearMap :=
    LinearMap.injective_iff_surjective.mp inj
  have m : f '' S ∈ 𝓝 (f x) := by
    rw [← a.hasStrictFDerivAt.map_nhds_eq_of_surj (LinearMap.range_eq_top.mpr onto)]
    exact image_mem_map near
  rw [Real.dimH_of_mem_nhds m]
  norm_num [Parameters]

def takeNine (Y : Fin 17 → Plane) : Parameters :=
  coord (fun i => Y (Fin.castLE (by decide : 9 ≤ 17) i))

theorem takeNine_analytic (Y : Fin 17 → Plane) : AnalyticAt ℝ takeNine Y := by
  have a : ∀ i, AnalyticAt ℝ (fun Z : Fin 17 → Plane => Z i) Y :=
    (analyticAt_pi_iff (f := fun i (Z : Fin 17 → Plane) => Z i)).mp analyticAt_id
  have b : AnalyticAt ℝ (fun Z : Fin 17 → Plane =>
      fun i => Z (Fin.castLE (by decide : 9 ≤ 17) i)) Y :=
    AnalyticAt.pi (f := fun i (Z : Fin 17 → Plane) => Z (Fin.castLE (by decide : 9 ≤ 17) i)) (fun _ => a _)
  exact (coord.toContinuousLinearMap.analyticAt _).comp b

theorem reference_records {S : Set Parameters} (sub : S ⊆ Wedge.Witness.allowed)
    (ne : (interior S).Nonempty) : dimH (trace (clock20 17) '' S) = 18 := by
  obtain ⟨x,hx⟩ := ne
  have h : x ∈ openNine (clock20 9) := Wedge.Nine.subsetNine (sub (interior_subset hx))
  obtain ⟨z,hz,reg⟩ := mem_closure_iff.mp ((regular_nine rank_clock).2 h) _
    isOpen_interior hx
  have e : dimH (flattened (clock20 9) '' S) = 18 :=
    regular_image (mem_interior_iff_mem_nhds.mp hz)
      (flatAnalytic _ z reg.1.1) reg.2
  have lower : dimH (takeNine '' (trace (clock20 17) '' S)) ≤
      dimH (trace (clock20 17) '' S) := analytic_image (fun Y _ => takeNine_analytic Y)
  rw [image_image] at lower
  change dimH (flattened (clock20 9) '' S) ≤ _ at lower
  rw [e] at lower
  apply le_antisymm _ lower
  apply (record_image (τ := clock20 17) (S := S) (fun _ h => (sub h).1)).trans
  rw [Real.dimH_of_nonempty_interior (show (interior S).Nonempty from ⟨x,hx⟩)]
  norm_num [Parameters]

#print axioms analytic_image
#print axioms record_image
#print axioms scale_image
#print axioms reference_records
end Wedge.Dimension
