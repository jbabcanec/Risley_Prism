import ArbitraryDimension
import Seventeen

/-! The scalar denominator on the reference chart may be complex.
Its vanishing set lies in the zero set of a nontrivial real coordinate.
The boundary cases have the same dimension bound. -/
noncomputable section
namespace Wedge.Dimension
open Set Wedge.AnalyticOptics Wedge.AnalyticOptics.Record
open Wedge.Witness Wedge.Specialization Wedge.Tenth
set_option maxHeartbeats 1700000
set_option maxRecDepth 4000

theorem complex_zeros {f : Parameters → ℂ} {U : Set Parameters}
    (a : AnalyticOnNhd ℝ f U) (conn : IsPreconnected U) (nz : ∃ z ∈ U, f z ≠ 0) :
    dimH {x ∈ U | f x = 0} ≤ 17 := by
  obtain ⟨z,hz,ne⟩ := nz
  have part : ∃ L : ℂ →L[ℝ] ℝ, L (f z) ≠ 0 := by
    by_cases e : (f z).re = 0
    · exact ⟨Complex.imCLM,fun h => ne (Complex.ext e h)⟩
    exact ⟨Complex.reCLM,e⟩
  obtain ⟨L,nonzero⟩ := part
  have b : AnalyticOnNhd ℝ (L ∘ f) U := fun x hx => (L.analyticAt _).comp (a x hx)
  apply le_trans (dimH_mono ?_) (analytic_zeros b conn ⟨z,hz,nonzero⟩)
  rintro x ⟨hx,zero⟩
  exact ⟨hx,by simp only [Function.comp_apply,zero,map_zero]⟩

theorem denominator (q : MvPolynomial (Fin 34) ℂ)
    (nz : ∃ z ∈ allowed, atRecord (Specialization.output scanner) q z ≠ 0) :
    dimH {x ∈ allowed | atRecord (Specialization.output scanner) q x = 0} ≤ 17 :=
  complex_zeros (analytic_eval (y := Specialization.output scanner)
    (fun i x hx => output_analytic i x hx.1) q) allowed_connected nz

theorem plane (i : Fin 18) (c : ℝ) : dimH {x : Parameters | x i = c} ≤ 17 := by
  have a : AnalyticOnNhd ℝ (fun x : Parameters => x i - c) univ := by
    intro x _
    have b : AnalyticAt ℝ (fun y : Parameters => y i) x :=
      (analyticAt_pi_iff (f := fun j (y : Parameters) => y j)).mp analyticAt_id i
    exact b.sub analyticAt_const
  have nz : ∃ z ∈ (univ : Set Parameters), z i - c ≠ 0 :=
    ⟨fun _ => c+1,mem_univ _,by simp⟩
  apply le_trans (dimH_mono ?_) (analytic_zeros a isPreconnected_univ nz)
  exact fun x hx => ⟨mem_univ _,sub_eq_zero.mpr hx⟩

theorem planes : dimH exceptionalPlanes ≤ 17 := by
  unfold exceptionalPlanes
  rw [dimH_union,dimH_iUnion,dimH_iUnion]
  exact max_le
    (iSup_le fun i => plane (Fin.castLE (by decide : 3 ≤ 18) i + 3) 0)
    (iSup_le fun i => plane (Fin.castLE (by decide : 3 ≤ 18) i + 9) 1)

#print axioms complex_zeros
#print axioms denominator
#print axioms plane
#print axioms planes
end Wedge.Dimension
