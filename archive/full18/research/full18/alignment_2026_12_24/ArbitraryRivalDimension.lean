import ArbitraryCritical
import ArbitraryCarriers

/-! Outside a set of Hausdorff dimension at most seventeen every
realization of a nine-position record is regular, even allowing unit
indices among the competitors. -/
noncomputable section
namespace Wedge.Dimension
open Set Filter Topology Wedge.AnalyticOptics Wedge.AnalyticOptics.Record
open Wedge.Arbitrary Wedge.Fold Wedge.Specialization Wedge.Tenth
set_option maxHeartbeats 2000000
set_option maxRecDepth 4000

theorem regular_pullback {f : Parameters → Parameters} {S A : Set Parameters}
    (a : AnalyticOnNhd ℝ f S) (reg : ∀ x ∈ S, Function.Injective (fderiv ℝ f x))
    (bound : dimH A ≤ 17) : dimH (S ∩ f ⁻¹' A) ≤ 17 := by
  by_contra! gt
  obtain ⟨x,⟨hx,_⟩,large⟩ := exists_mem_nhdsWithin_lt_dimH_of_lt_dimH gt
  let L := (fderiv ℝ f x).toLinearMap
  have inj : Function.Injective L := reg x hx
  have onto : Function.Surjective L := LinearMap.injective_iff_surjective.mp inj
  let e := (LinearEquiv.ofBijective L ⟨inj,onto⟩).toContinuousLinearEquiv
  have d : HasStrictFDerivAt f (e : Parameters →L[ℝ] Parameters) x :=
    (a x hx).hasStrictFDerivAt
  let g := d.localInverse f e x
  obtain ⟨k,V,hV,lip⟩ := d.to_localInverse.exists_lipschitzOnWith
  have small : dimH (g '' (V ∩ A)) ≤ 17 :=
    (lip.mono (show V ∩ A ⊆ V from inter_subset_left)).dimH_image_le.trans
      ((dimH_mono inter_subset_right).trans bound)
  apply (large _ ?_).not_ge small
  have b : ∀ᶠ y in 𝓝 x, f y ∈ V := d.continuousAt.preimage_mem_nhds hV
  filter_upwards [self_mem_nhdsWithin,d.eventually_left_inverse.filter_mono nhdsWithin_le_nhds,
    b.filter_mono nhdsWithin_le_nhds] with y hy ey fy
  exact ⟨f y,⟨fy,hy.2⟩,ey⟩

def eligible (τ : Fin 9 → ℝ) := {x ∈ domain τ | indicesAtLeastOne x}

theorem rivals_dimension {τ : Fin 9 → ℝ} (w : RankWitness τ) :
    dimH {x ∈ eligible τ | ¬ {y ∈ eligible τ | trace τ y = trace τ x}.Countable} ≤ 17 := by
  let F := flattened τ
  let B := singular τ ∪ (domain τ ∩ exceptionalPlanes)
  let G := regular F (openNine τ)
  have small : dimH B ≤ 17 := by
    unfold B
    rw [dimH_union]
    exact max_le (singular_dimension w) ((dimH_mono inter_subset_right).trans planes)
  have image : dimH (F '' B) ≤ 17 := by
    apply le_trans (analytic_image ?_) small
    rintro x (h|h)
    · exact flatAnalytic τ x h.1.1
    · exact flatAnalytic τ x h.1
  have back : dimH (G ∩ F ⁻¹' (F '' B)) ≤ 17 :=
    regular_pullback (fun x hx => flatAnalytic τ x hx.1.1) (fun _ hx => hx.2) image
  have good (x : Parameters) (dx : x ∈ eligible τ) (nb : x ∉ B) : x ∈ G := by
    have idx (i : Fin 3) : 1 < ((unpack x).rotor i).glass :=
      lt_of_le_of_ne (dx.2 i) fun e => nb (Or.inr ⟨dx.1,Or.inr (mem_iUnion.mpr ⟨i,e.symm⟩)⟩)
    exact ⟨⟨dx.1,idx⟩,(flat_regular dx.1).mpr (Classical.byContradiction fun h =>
      nb (Or.inl ⟨⟨dx.1,idx⟩,h⟩))⟩
  apply le_trans (dimH_mono (t := B ∪ (G ∩ F ⁻¹' (F '' B))) ?_)
  · rw [dimH_union]
    exact max_le small back
  rintro x ⟨dx,large⟩
  by_cases bx : x ∈ B
  · exact Or.inl bx
  right
  refine ⟨good x dx bx,Classical.byContradiction ?_⟩
  intro free
  have same (y : Parameters) (dy : y ∈ eligible τ) (eq : F y = F x) : y ∈ G :=
    good y dy (fun by' => free ⟨y,by',eq⟩)
  apply large
  apply (countable_fiber (f := F) (D := openNine τ)
    (fun z hz => flatAnalytic τ z hz.1) openNine_open (F x)
    (fun y hy e => (same y ⟨hy.1,fun i => (hy.2 i).le⟩ e).2)).mono
  rintro y ⟨dy,e⟩
  exact ⟨(same y dy (congrArg coord e)).1,congrArg coord e⟩

#print axioms regular_pullback
#print axioms rivals_dimension
end Wedge.Dimension
