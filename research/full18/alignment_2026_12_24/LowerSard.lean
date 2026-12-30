import FiniteChart
import Mathlib.MeasureTheory.Function.Jacobian

/-! The critical values of the eighteen-dimensional scanner in any
linear coordinates have Haar measure zero. The domain need not be
bounded. No properness or finite-fiber condition is used. -/
noncomputable section
open Set MeasureTheory
namespace Wedge.Fold
open Wedge.AnalyticOptics
set_option maxHeartbeats 1500000

theorem critical_null {f : Record.Parameters → Record.Parameters}
    {D : Set Record.Parameters} (h : AnalyticOnNhd ℝ f D) :
    Measure.addHaar (f '' {x ∈ D | ¬ Function.Injective (fderiv ℝ f x)}) = 0 := by
  apply addHaar_image_eq_zero_of_det_fderivWithin_eq_zero
    (f' := fderiv ℝ f) Measure.addHaar
  · intro x hx
    exact (h x hx.1).differentiableAt.hasFDerivAt.hasFDerivWithinAt
  · intro x hx
    change LinearMap.det (fderiv ℝ f x).toLinearMap = 0
    apply LinearMap.det_eq_zero_iff_ker_ne_bot.mpr
    exact fun hker => hx.2 (LinearMap.ker_eq_bot.mp hker)

theorem critical_empty {f : Record.Parameters → Record.Parameters}
    {D : Set Record.Parameters} (h : AnalyticOnNhd ℝ f D) (_o : IsOpen D) :
    interior (f '' {x ∈ D | ¬ Function.Injective (fderiv ℝ f x)}) = ∅ := by
  by_contra hn
  have pos := isOpen_interior.measure_pos Measure.addHaar (Set.nonempty_iff_ne_empty.mpr hn)
  exact pos.ne' (measure_mono_null interior_subset (critical_null h))

#print axioms critical_null
#print axioms critical_empty
end Wedge.Fold
