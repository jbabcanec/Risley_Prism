import Mathlib.Analysis.Normed.Module.HahnBanach
import Mathlib.Analysis.Normed.Module.FiniteDimension
import Mathlib.Analysis.Analytic.Linear
import Mathlib.Analysis.Analytic.Constructions
noncomputable section
namespace Wedge.Local
open Set Filter Topology
set_option maxHeartbeats 2000000
set_option maxRecDepth 4000
variable {E : Type} [NormedAddCommGroup E] [NormedSpace ℝ E]

/-- Select a complement to a spatial direction, keeping the measured
time as the second coordinate of the base. A continuous right inverse
suffices for the local calculation. -/
theorem chart [FiniteDimensional ℝ E] (x v : E) (t : ℝ) (hv : v ≠ 0) :
    ∃ K : Submodule ℝ E, Module.finrank ℝ K < Module.finrank ℝ E ∧
      ∃ (L : (K × ℝ) × ℝ → E × ℝ) (R : E × ℝ → (K × ℝ) × ℝ),
        (∀ z, AnalyticAt ℝ L z) ∧ Continuous R ∧
        (∀ z, L (R z) = z) ∧ R (x,t) = ((0,t),0) ∧
        (∀ z, (L z).2 = z.1.2) ∧ (∀ r, L ((0,t),r) = (x + r • v,t)) := by
  obtain ⟨d,_,hd⟩ := exists_dual_vector ℝ v (norm_ne_zero_iff.mpr hv)
  have nonzero : d v ≠ 0 := by
    rw [hd]
    exact norm_ne_zero_iff.mpr hv
  let l : E →L[ℝ] ℝ := (d v)⁻¹ • d
  have lv : l v = 1 := inv_mul_cancel₀ nonzero
  let K := LinearMap.ker l.toLinearMap
  have proper : K ≠ ⊤ := by
    intro h
    have m : v ∈ K := by rw [h]; trivial
    exact one_ne_zero (lv.symm.trans (show l v = 0 from m))
  let P : E → K := fun y => ⟨y - l y • v, by
    change l (y - l y • v) = 0
    rw [map_sub,map_smul,lv,smul_eq_mul,mul_one,sub_self]⟩
  have cp : Continuous P := by
    exact (continuous_id.sub (l.continuous.smul continuous_const)).subtype_mk _
  have pz : P 0 = 0 := Subtype.ext (by simp [P])
  let L := fun z : (K × ℝ) × ℝ => (x + (z.1.1 : E) + z.2 • v,z.1.2)
  let R := fun z : E × ℝ => ((P (z.1 - x),z.2),l (z.1 - x))
  refine ⟨K,Submodule.finrank_lt proper,L,R,?_,?_,?_,?_,fun _ => rfl,?_⟩
  · intro z
    have a : AnalyticAt ℝ (fun y : (K × ℝ) × ℝ => (y.1.1 : E)) z :=
      (K.subtypeL.analyticAt _).comp (f := fun y : (K × ℝ) × ℝ => y.1.1)
        (analyticAt_fst.comp analyticAt_fst)
    exact ((analyticAt_const.add a).add (analyticAt_snd.smul analyticAt_const)).prod
      (analyticAt_snd.comp analyticAt_fst)
  · have c : Continuous (fun z : E × ℝ => z.1 - x) := continuous_fst.sub continuous_const
    exact ((cp.comp c).prodMk continuous_snd).prodMk (l.continuous.comp c)
  · intro z
    change (x + (z.1 - x - l (z.1 - x) • v) + l (z.1 - x) • v,z.2) = z
    rw [add_assoc,sub_add_cancel,add_sub_cancel]
  · simp [R,pz]
  · intro r
    simp [L]

#print axioms chart
end Wedge.Local
