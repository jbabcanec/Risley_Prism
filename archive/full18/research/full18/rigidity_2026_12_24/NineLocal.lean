import NineNative

/-! Local identification from nine samples on the nine-only chart.
The witness of WitnessTheorem is in the smaller 17-chart. Its first
eighteen derivative rows remain analytic on the larger 9-chart. -/
noncomputable section
namespace Wedge.Nine
open Wedge.AnalyticOptics Wedge.NativeRank Wedge.Witness
open Matrix Filter Topology
set_option maxHeartbeats 1800000
variable {x : Record.Parameters}

theorem nine_D (hx : x ∈ domainNine) (v : Record.Parameters) :
    fderiv ℝ nine x v = (firstRows 18 * jacobian x) *ᵥ v := by
  funext j
  have h := fderiv_apply (coordinates hx).differentiableAt j
  have e : fderiv ℝ nine x v j =
      fderiv ℝ (output (Fin.castLE (by decide : 18 ≤ 34) j)) x v :=
    (congrArg (fun f : Record.Parameters →L[ℝ] ℝ => f v) h).symm
  rw [e,← jacobian_apply]
  simp only [Matrix.mulVec,dotProduct,firstRows_apply (by decide : 18 ≤ 34)]

/-- Invertibility of a square certificate survives removal of its
right coordinate map. No inverse for that map needs to be supplied. -/
theorem nine_injective (hx : x ∈ domainNine)
    (C : Matrix (Fin 18) (Fin 18) ℝ)
    (inj : Function.Injective (firstRows 18 * jacobian x * C).mulVec) :
    Function.Injective (fderiv ℝ nine x) := by
  have det := (Matrix.isUnit_iff_isUnit_det _).mp (mulVec_injective_iff_isUnit.mp inj)
  rw [Matrix.det_mul,isUnit_iff_ne_zero] at det
  have nz : (firstRows 18 * jacobian x).det ≠ 0 := left_ne_zero_of_mul det
  have base := mulVec_injective_iff_isUnit.mpr
    ((Matrix.isUnit_iff_isUnit_det _).mpr (isUnit_iff_ne_zero.mpr nz))
  intro u v eq
  apply base
  rw [← nine_D hx,← nine_D hx]
  exact eq

/-- An actual local inverse in the 18 ordered scalar coordinates. -/
theorem nine_inverse (hx : x ∈ domainNine)
    (C : Matrix (Fin 18) (Fin 18) ℝ)
    (inj : Function.Injective (firstRows 18 * jacobian x * C).mulVec) :
    ∃ g : Record.Parameters → Record.Parameters, ∀ᶠ y in 𝓝 x, g (nine y) = y := by
  let L := (fderiv ℝ nine x).toLinearMap
  have one : Function.Injective L := nine_injective hx C inj
  have onto : Function.Surjective L := LinearMap.injective_iff_surjective.mp one
  let e := (LinearEquiv.ofBijective L ⟨one,onto⟩).toContinuousLinearEquiv
  have d : HasStrictFDerivAt nine (e : Record.Parameters →L[ℝ] Record.Parameters) x :=
    (coordinates hx).hasStrictFDerivAt
  exact ⟨_,d.eventually_left_inverse⟩

/-- The original, ordered nine-exposure record is injective on a
physical open neighborhood of the given point. -/
theorem local_nine (hx : x ∈ domainNine)
    (C : Matrix (Fin 18) (Fin 18) ℝ)
    (inj : Function.Injective (firstRows 18 * jacobian x * C).mulVec) :
    ∃ U : Set Record.Parameters, IsOpen U ∧ x ∈ U ∧
      U ⊆ domainNine ∧ Set.InjOn (Record.trace (Record.clock20 9)) U := by
  obtain ⟨g,hg⟩ := nine_inverse hx C inj
  have domain := (Record.chart20 9).1.mem_nhds hx
  have both : {y | g (nine y) = y} ∩ domainNine ∈ 𝓝 x :=
    inter_mem hg domain
  obtain ⟨U,subset,op,mem⟩ := mem_nhds_iff.mp both
  refine ⟨U,op,mem,fun _ a => (subset a).2,?_⟩
  intro y hy z hz eq
  have a : g (nine y)=y := (subset hy).1
  have b : g (nine z)=z := (subset hz).1
  exact a.symm.trans ((congrArg g (nine_trace eq)).trans b)


theorem derivativeRows (C : Matrix (Fin 18) (Fin 18) ℝ)
    (i j : Fin 18) :
    AnalyticOnNhd ℝ (fun x => (firstRows 18 * jacobian x * C) i j) openNine := by
  let k := Fin.castLE (by decide : 18 ≤ 34) i
  let f (a : Fin 18) (x : Record.Parameters) := jacobian x k a * C a j
  have eq : (fun x => (firstRows 18 * jacobian x * C) i j) = ∑ a, f a := by
    funext x
    rw [Matrix.mul_apply]
    simp only [firstRows_apply (by decide : 18 ≤ 34), Finset.sum_apply, f, k]
  rw [eq]
  apply Finset.analyticOnNhd_sum
  intro a _
  have h : AnalyticOnNhd ℝ (fun x => jacobian x k a) openNine := by
    intro y hy
    have q := (analyticAt_pi_iff (f := fun j z => nine z j)
      (e:=y) (𝕜:=ℝ)).mp (coordinates hy.1) i
    let eval := ContinuousLinearMap.apply ℝ ℝ (Pi.single a 1 : Record.Parameters)
    exact (eval.analyticAt (fderiv ℝ (output k) y)).comp (f := fderiv ℝ (output k)) q.fderiv
  exact h.mul analyticOnNhd_const

theorem localOpen :
    ∃ G : Set Record.Parameters, IsOpen G ∧ G ⊆ openNine ∧ openNine ⊆ closure G ∧
      ∀ x ∈ G, ∃ U : Set Record.Parameters, IsOpen U ∧ x ∈ U ∧
        U ⊆ domainNine ∧ Set.InjOn (Record.trace (Record.clock20 9)) U := by
  obtain ⟨t,ht,f,m⟩ := (center_inside.and (center_factors.and both_real)).exists
  obtain ⟨C,eq⟩ := factor18 f.2.1 f.2.2
  let M (x : Record.Parameters) := firstRows 18 * jacobian x * C
  let A := {x ∈ openNine | Function.Injective (M x).mulVec}
  obtain ⟨op,dense⟩ : IsOpen A ∧ openNine ⊆ closure A :=
    Persistence.generic_rank openNine_open preconnected M
      (derivativeRows C) ⟨center t,subsetNine ht,by rw [eq] at m; exact m.2⟩
  exact ⟨A,op,fun _ h => h.1,dense,fun _ h => local_nine h.1.1 C h.2⟩

#print axioms derivativeRows
#print axioms localOpen
end Wedge.Nine
