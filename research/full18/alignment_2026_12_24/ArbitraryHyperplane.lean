import FiniteChart
import Mathlib.Topology.MetricSpace.HausdorffDimension
import Mathlib.Analysis.Analytic.IteratedFDeriv
import Mathlib.Analysis.Analytic.Uniqueness
import Mathlib.Analysis.Calculus.InverseFunctionTheorem.FDeriv

/-! A scalar regular level in eighteen dimensions has local Hausdorff
dimension at most seventeen. The coordinate change has identity
derivative and sends the zero set into a fixed linear hyperplane. -/
noncomputable section
namespace Wedge.Dimension
open Set Filter Topology Wedge.AnalyticOptics.Record
set_option maxHeartbeats 1800000
set_option maxRecDepth 4000

theorem hyperplane (D : Parameters →L[ℝ] ℝ) (u : Parameters) (one : D u = 1) :
    dimH {y | D y = 0} ≤ 17 := by
  let K := LinearMap.ker D.toLinearMap
  have proper : K ≠ ⊤ := by
    intro e
    have m : u ∈ K := e.symm ▸ (show u ∈ (⊤ : Submodule ℝ Parameters) from trivial)
    have z : D u = 0 := m
    exact one_ne_zero (one.symm.trans z)
  have rank : Module.finrank ℝ K ≤ 17 := by
    have r := Submodule.finrank_lt proper
    rw [show Module.finrank ℝ Parameters = 18 by simp [Parameters]] at r
    omega
  have iso : Isometry (fun y : K => (y.val : Parameters)) := isometry_subtype_coe
  have hd := iso.dimH_image univ
  rw [Real.dimH_univ_eq_finrank K] at hd
  apply le_trans (dimH_mono (t := (fun y : K => y.val) '' univ) ?_)
  · exact hd.le.trans (by exact_mod_cast rank)
  exact fun y hy => ⟨⟨y,hy⟩,mem_univ _,rfl⟩

theorem local_bound {S : Set Parameters} {f : Parameters → ℝ} {x : Parameters}
    {D : Parameters →L[ℝ] ℝ} (h : HasStrictFDerivAt f D x)
    (v : Parameters) (nz : D v ≠ 0) (sub : ∀ y ∈ S, f y = 0) :
    ∃ T ∈ 𝓝[S] x, dimH T ≤ 17 := by
  let u := (D v)⁻¹ • v
  have one : D u = 1 := by
    simp only [u,map_smul,smul_eq_mul,inv_mul_cancel₀ nz]
  let F : Parameters → Parameters := fun y => y + (f y - D y) • u
  let e := ContinuousLinearEquiv.refl ℝ Parameters
  have diff : HasStrictFDerivAt F (e : Parameters →L[ℝ] Parameters) x := by
    have a := (hasStrictFDerivAt_id (𝕜 := ℝ) x).add
      ((h.sub D.hasStrictFDerivAt).smul_const u)
    have z : (D - D).smulRight u = 0 := by ext y i; simp
    rw [z,add_zero] at a
    exact a
  let g := diff.localInverse F e x
  obtain ⟨k,V,hV,lip⟩ := diff.to_localInverse.exists_lipschitzOnWith
  let L := V ∩ {y | D y = 0}
  have small : dimH (g '' L) ≤ 17 :=
    (lip.mono (show L ⊆ V from inter_subset_left)).dimH_image_le.trans
      ((dimH_mono inter_subset_right).trans (hyperplane D u one))
  refine ⟨g '' L,?_,small⟩
  have a : ∀ᶠ y in 𝓝 x, g (F y) = y := diff.eventually_left_inverse
  have b : ∀ᶠ y in 𝓝 x, F y ∈ V := diff.continuousAt.preimage_mem_nhds hV
  filter_upwards [self_mem_nhdsWithin, a.filter_mono nhdsWithin_le_nhds,
    b.filter_mono nhdsWithin_le_nhds] with y hy ey fy
  refine ⟨F y,⟨fy,?_⟩,ey⟩
  change D (y + (f y - D y) • u) = 0
  rw [map_add,map_smul,sub y hy,one,smul_eq_mul,mul_one]
  ring

#print axioms hyperplane
#print axioms local_bound
end Wedge.Dimension
