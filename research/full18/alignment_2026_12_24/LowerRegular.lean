import LowerValues
import Mathlib.Analysis.Calculus.InverseFunctionTheorem.FDeriv

/-! A single ambiguous open set upgrades to an open family of pairs of
regular solutions. One uses an ordinary local inverse at each of two
distinct preimages of a common regular value. -/
noncomputable section
open Set Filter Topology
namespace Wedge.Fold
open Wedge.AnalyticOptics Wedge.AnalyticOptics.Record
set_option maxHeartbeats 1800000

theorem regular_image {f : Parameters → Parameters} {x : Parameters}
    (h : AnalyticAt ℝ f x) (inj : Function.Injective (fderiv ℝ f x))
    {U : Set Parameters} (u : U ∈ 𝓝 x) :
    ∀ᶠ z in 𝓝 (f x), ∃ x' ∈ U, f x' = z ∧ Function.Injective (fderiv ℝ f x') := by
  let d := (fderiv ℝ f x).toLinearMap
  have hbij : Function.Bijective d := ⟨inj,LinearMap.injective_iff_surjective.mp inj⟩
  let e := (LinearEquiv.ofBijective d hbij).toContinuousLinearEquiv
  have he : HasStrictFDerivAt f (e : Parameters →L[ℝ] Parameters) x := h.hasStrictFDerivAt
  have n : (fderiv ℝ f x).det ≠ 0 := by
    intro zero
    exact (LinearMap.det_eq_zero_iff_ker_ne_bot (f := d)).mp zero
      (LinearMap.ker_eq_bot.mpr inj)
  have cont : ContinuousAt (fun y => (fderiv ℝ f y).det) x :=
    ContinuousLinearMap.continuous_det.continuousAt.comp h.fderiv.continuousAt
  rw [← he.map_nhds_eq_of_equiv,eventually_map]
  filter_upwards [u,cont.eventually_ne n] with v hv nz
  refine ⟨v,hv,rfl,?_⟩
  have ker : (fderiv ℝ f v).toLinearMap.ker = ⊥ := by
    by_contra ne
    exact nz (LinearMap.det_eq_zero_iff_ker_ne_bot.mpr ne)
  exact LinearMap.ker_eq_bot.mp ker

variable {time : Fin 9 → ℝ} {A : Set Parameters}

def RegularMultiple (time : Fin 9 → ℝ) (A : Set Parameters) :=
  ∃ V : Set Nine, IsOpen V ∧ V.Nonempty ∧ ∀ z ∈ V,
    ∃ x ∈ A ∩ domain time, ∃ y ∈ A ∩ domain time,
      x ≠ y ∧ Record.trace time x = z ∧ Record.trace time y = z ∧
      Function.Injective (fderiv ℝ (Record.trace time) x) ∧
      Function.Injective (fderiv ℝ (Record.trace time) y)

theorem regular_multiple (o : IsOpen A) (ambiguity : Multiple time A) :
    RegularMultiple time A := by
  obtain ⟨x,hx,y,hy,ne,eq,ix,iy⟩ := from_ambiguity ambiguity
  obtain ⟨U,V,ou,ov,ux,vy,dis⟩ := t2_separation ne
  have od := o.inter (finiteChart time).1
  have first := regular_image (flatAnalytic time x hx.2) ((flat_regular hx.2).mpr ix)
    ((od.inter ou).mem_nhds ⟨hx,ux⟩)
  have last := regular_image (flatAnalytic time y hy.2) ((flat_regular hy.2).mpr iy)
    ((od.inter ov).mem_nhds ⟨hy,vy⟩)
  have same : flattened time x = flattened time y := congrArg coord eq
  rw [← same] at last
  have both := (coord.continuous.continuousAt (x := Record.trace time x)).eventually (first.and last)
  obtain ⟨W,sub,op,mem⟩ := mem_nhds_iff.mp both
  refine ⟨W,op,⟨_,mem⟩,?_⟩
  intro z wz
  obtain ⟨⟨a,⟨ha,ua⟩,ea,ra⟩,⟨b,⟨hb,vb⟩,eb,rb⟩⟩ := sub wz
  exact ⟨a,ha,b,hb,fun e => disjoint_left.mp dis ua (e.symm ▸ vb),
    coord.injective ea,coord.injective eb,(flat_regular ha.2).mp ra,(flat_regular hb.2).mp rb⟩

#print axioms regular_image
#print axioms regular_multiple
end Wedge.Fold
