import FoldReduction
import Mathlib.Analysis.Calculus.FDeriv.Analytic

/-! Only two spatial coefficients of a convergent power series enter
the fold argument. The cubic error estimate is uniform as the spatial
direction varies. -/
noncomputable section
open Filter Topology Set Matrix
namespace Wedge.Fold
set_option maxHeartbeats 1500000

abbrev Series := FormalMultilinearSeries ℝ Full Coord
def liftDir (v : Coord) : Full := (0,v)
def variation (y : ℝ × Coord) : Full := y.1 • liftDir y.2

variable {F : Full → Coord} {x : Full} {P : Series} {t : ℝ}

def err (F : Full → Coord) (P : Series) (x : Full) (y : ℝ × Coord) :=
  (y.1^2)⁻¹ • (F (x + variation y) - P.partialSum 3 (variation y))

theorem err_zero (v : Coord) : err F P x (0,v) = 0 := by simp [err]

theorem err_cont (h : HasFPowerSeriesAt F P x) (v : Coord) :
    ContinuousAt (err F P x) (0,v) := by
  obtain ⟨c,_,bound⟩ := (h.isBigO_sub_partialSum_pow 3).exists_nonneg
  have cv : Continuous variation := by unfold variation liftDir; fun_prop
  have to0 : Tendsto variation (𝓝 (0,v)) (𝓝 0) := by
    simpa [variation] using cv.tendsto (0,v)
  let a : ℝ × Coord → ℝ := fun y => c * ‖y.1‖ * ‖liftDir y.2‖^3
  have ca : Continuous a := by unfold a liftDir; fun_prop
  have ta : Tendsto a (𝓝 (0,v)) (𝓝 0) := by simpa [a] using ca.tendsto (0,v)
  rw [ContinuousAt,err_zero]
  apply squeeze_zero_norm' _ ta
  filter_upwards [to0.eventually bound.bound] with y hy
  change ‖F (x + variation y) - P.partialSum 3 (variation y)‖ ≤ c * ‖‖variation y‖ ^ 3‖ at hy
  rw [norm_pow,Real.norm_of_nonneg (norm_nonneg _)] at hy
  rw [err,norm_smul,norm_inv,norm_pow]
  refine (mul_le_mul_of_nonneg_left hy (by positivity : 0 ≤ (‖y.1‖ ^ 2)⁻¹)).trans ?_
  rw [variation,norm_smul]
  unfold a
  by_cases hz : y.1 = 0
  · simp [hz]
  · have hn := norm_ne_zero_iff.mpr hz
    apply le_of_eq
    field_simp

theorem sum_three (h : HasFPowerSeriesAt F P x)
    (d : ∀ v : Coord, P 1 (fun _ => liftDir v) = (raw t).mulVec v) (y : ℝ × Coord) :
    P.partialSum 3 (variation y) =
      F x + y.1 • (raw t).mulVec y.2 + y.1^2 • P 2 (fun _ => liftDir y.2) := by
  have factor (i : ℕ) : P i (fun _ => variation y) =
      y.1^i • P i (fun _ => liftDir y.2) := by
    simpa [variation] using (P i).map_smul_univ (fun _ => y.1) (fun _ => liftDir y.2)
  simp only [FormalMultilinearSeries.partialSum,Finset.sum_range_succ,Finset.range_zero,
    Finset.sum_empty,zero_add,h.coeff_zero,factor 1,factor 2,pow_one,d]

theorem series_taylor (h : HasFPowerSeriesAt F P x)
    (d : ∀ v : Coord, P 1 (fun _ => liftDir v) = (raw t).mulVec v)
    (q : P 2 (fun _ => liftDir (tangent t)) = (((pivot:ℝ)⁻¹)^2 / 2) • secondVector t) :
    RawTaylor F x t := by
  let a : ℝ × Coord → Coord := fun y => P 2 (fun _ => liftDir y.2)
  have ca : Continuous a := (P 2).cont.comp
    (show Continuous (fun y : ℝ × Coord => fun _ : Fin 2 => liftDir y.2) by
      unfold liftDir; fun_prop)
  refine ⟨fun y => a y + err F P x y,ca.continuousAt.add (err_cont h _),?_,?_⟩
  · simp only [err_zero,add_zero]
    exact q
  · apply Filter.Eventually.of_forall
    intro y
    by_cases hz : y.1 = 0
    · simp [hz]
    · have ez : x + variation y = (x.1,x.2 + y.1 • y.2) := by
        ext <;> simp [variation,liftDir]
      rw [← ez,smul_add,← add_assoc,err,smul_inv_smul₀ (pow_ne_zero 2 hz),
        sum_three h d]
      unfold a
      abel

#print axioms err_cont
#print axioms sum_three
#print axioms series_taylor
end Wedge.Fold
