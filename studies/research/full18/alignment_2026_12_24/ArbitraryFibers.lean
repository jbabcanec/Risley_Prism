import LowerSard
import TenthReference

/-! At a regular scanner the observed record is locally invertible.
Countability on a noncompact domain follows from a countable basis,
with no uniform separation of competing realizations. -/
noncomputable section
namespace Wedge.Arbitrary
open Set Filter Topology TopologicalSpace Wedge.AnalyticOptics.Record
set_option maxHeartbeats 1400000
variable {D G : Set Parameters} {f : Parameters → Parameters}

theorem local_inverse {x : Parameters} (h : AnalyticAt ℝ f x)
    (inj : Function.Injective (fderiv ℝ f x)) (near : D ∈ 𝓝 x) :
    ∃ U : Set Parameters, IsOpen U ∧ x ∈ U ∧ U ⊆ D ∧ InjOn f U := by
  let L := (fderiv ℝ f x).toLinearMap
  have one : Function.Injective L := inj
  have onto : Function.Surjective L := LinearMap.injective_iff_surjective.mp one
  let e := (LinearEquiv.ofBijective L ⟨one,onto⟩).toContinuousLinearEquiv
  have d : HasStrictFDerivAt f (e : Parameters →L[ℝ] Parameters) x := h.hasStrictFDerivAt
  let g := d.localInverse f e x
  have both : {y | g (f y) = y} ∩ D ∈ 𝓝 x := inter_mem d.eventually_left_inverse near
  obtain ⟨U,sub,op,mem⟩ := mem_nhds_iff.mp both
  refine ⟨U,op,mem,fun _ a => (sub a).2,?_⟩
  intro y hy z hz eq
  have a : g (f y) = y := (sub hy).1
  exact a.symm.trans ((congrArg g eq).trans (sub hz).1)

theorem countable_fiber (h : AnalyticOnNhd ℝ f D) (op : IsOpen D)
    (z : Parameters) (reg : ∀ x ∈ D, f x = z → Function.Injective (fderiv ℝ f x)) :
    {x ∈ D | f x = z}.Countable := by
  let F := {x ∈ D | f x = z}
  obtain ⟨B,ct,_,base⟩ := exists_countable_basis Parameters
  have choose (x : F) : ∃ V : B, x.val ∈ V.val ∧ InjOn f V.val := by
    obtain ⟨U,o,m,_,i⟩ := local_inverse (h x.val x.property.1)
      (reg _ x.property.1 x.property.2) (op.mem_nhds x.property.1)
    obtain ⟨V,b,v,s⟩ := base.exists_subset_of_mem_open m o
    exact ⟨⟨V,b⟩,v,i.mono s⟩
  choose U hU using choose
  obtain ⟨⟨q,iq⟩⟩ := ct.to_subtype
  apply countable_coe_iff.mp
  refine ⟨⟨q ∘ U,iq.comp ?_⟩⟩
  intro x y eq
  have m : y.val ∈ (U x).val := by rw [eq]; exact (hU y).1
  exact Subtype.ext ((hU x).2 (hU x).1 m (x.property.2.trans y.property.2.symm))

theorem thin_regular_preimage (h : AnalyticOnNhd ℝ f G) (op : IsOpen G)
    (reg : ∀ x ∈ G, Function.Injective (fderiv ℝ f x))
    {A : Set Parameters} (c : IsSigmaCompact A) (empty : interior A = ∅) :
    IsMeagre (G ∩ f ⁻¹' A) := by
  obtain ⟨K,k,e⟩ := c
  have thin (n : ℕ) : IsMeagre (G ∩ f ⁻¹' K n) := by
    let V := G ∩ f ⁻¹' (K n)ᶜ
    have o : IsOpen V := h.continuousOn.isOpen_inter_preimage op (k n).isClosed.isOpen_compl
    apply (Tenth.edge o).mono
    rintro x ⟨hx,cx⟩
    refine ⟨mem_closure_iff.mpr ?_,fun hV => hV.2 cx⟩
    intro W ow wx
    have onto : Function.Surjective (fderiv ℝ f x).toLinearMap :=
      LinearMap.injective_iff_surjective.mp (reg x hx)
    have near : f '' (W ∩ G) ∈ 𝓝 (f x) := by
      rw [← (h x hx).hasStrictFDerivAt.map_nhds_eq_of_surj (LinearMap.range_eq_top.mpr onto)]
      exact image_mem_map ((ow.inter op).mem_nhds ⟨wx,hx⟩)
    by_contra hn
    have sub : f '' (W ∩ G) ⊆ A := by
      rintro z ⟨y,⟨wy,gy⟩,rfl⟩
      rw [← e]
      apply mem_iUnion.mpr
      exact ⟨n,Classical.byContradiction fun bad => hn ⟨y,wy,gy,bad⟩⟩
    have hit : f x ∈ interior A := mem_interior_iff_mem_nhds.mpr (mem_of_superset near sub)
    rw [empty] at hit
    exact hit
  apply (isMeagre_iUnion thin).mono
  rintro x ⟨hx,fx⟩
  change f x ∈ A at fx
  rw [← e] at fx
  obtain ⟨n,hn⟩ := mem_iUnion.mp fx
  exact mem_iUnion.mpr ⟨n,hx,hn⟩

#print axioms local_inverse
#print axioms countable_fiber
#print axioms thin_regular_preimage
end Wedge.Arbitrary
