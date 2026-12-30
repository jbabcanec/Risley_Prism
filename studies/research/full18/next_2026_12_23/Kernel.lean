import WitnessBridge
import Mathlib.MeasureTheory.Integral.IntervalIntegral.FundThmCalculus
import Mathlib.Analysis.Calculus.Deriv.Pow
import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Analysis.Calculus.Deriv.Add

namespace PhaseScan
noncomputable section
open MeasureTheory

def tickWeight (v : ℝ) := (15/16) * (1-v^2)^2

private theorem tickCont : Continuous tickWeight := by
  unfold tickWeight
  fun_prop

theorem tick_mass : (∫ v in (-1 : ℝ)..1, tickWeight v) = 1 := by
  let F := fun x : ℝ => (15/16) * x - (5/8) * x^3 + (3/16) * x^5
  have h (x : ℝ) : HasDerivAt F (tickWeight x) x := by
    have d := hasDerivAt_id' x
    convert (((d.const_mul (15/16)).sub ((d.pow 3).const_mul (5/8))).add
      ((d.pow 5).const_mul (3/16))) using 1 <;> first | rfl | (unfold tickWeight; ring)
  rw [intervalIntegral.integral_eq_sub_of_hasDerivAt (fun x _ => h x)
    (tickCont.intervalIntegrable _ _)]
  norm_num [F]

private theorem tick_continuous {g : ℝ → ℝ} (hg : UnitTick g) : Continuous g := by
  have h : LipschitzWith 1 g := by
    apply lipschitzWith_iff_dist_le_mul.mpr
    intro x y
    simpa only [Real.dist_eq, NNReal.coe_one, one_mul] using hg x y
  exact h.continuous

def tickMean (f : ℝ → ℝ) := ∫ v in (-1 : ℝ)..1, f (v/64) * tickWeight v

theorem tick_mean_mono (f g : ℝ → ℝ) (d : ℝ) (hf : UnitTick f) (hg : UnitTick g)
    (h : ∀ x : ℝ, |x| ≤ 1/64 → f x ≤ g x + d) :
    tickMean f ≤ tickMean g + d := by
  have int (k : ℝ → ℝ) (hk : UnitTick k) :
      IntervalIntegrable (fun v => k (v/64)*tickWeight v) volume (-1 : ℝ) 1 :=
    (((tick_continuous hk).comp (continuous_id.div_const 64)).mul tickCont).intervalIntegrable _ _
  have e : IntervalIntegrable (fun v => d * tickWeight v) volume (-1 : ℝ) 1 :=
    (continuous_const.mul tickCont).intervalIntegrable _ _
  have le := intervalIntegral.integral_mono_on (by norm_num : (-1 : ℝ) ≤ 1)
    (int f hf) ((int g hg).add e) (by
      intro x hx
      have hx' : |x / 64| ≤ 1 / 64 := by
        rw [abs_le]
        exact ⟨by linarith [hx.1], by linarith [hx.2]⟩
      have hp : 0 ≤ tickWeight x := by unfold tickWeight; positivity
      change f (x/64)*tickWeight x ≤ g (x/64)*tickWeight x + d*tickWeight x
      rw [← add_mul]
      exact mul_le_mul_of_nonneg_right (h _ hx') hp)
  rw [intervalIntegral.integral_add (int g hg) e, intervalIntegral.integral_const_mul,
      tick_mass,mul_one] at le
  exact le

def quarticTick : TickAverage where
  avg := tickMean
  constant := by
    intro v
    unfold tickMean
    rw [intervalIntegral.integral_const_mul,tick_mass,mul_one]
  compare := tick_mean_mono

theorem quartic_tick_bounds {a : ℤ → ℝ} (step : ∀ i, |a (i+1)-a i| ≤ 1) :
    UnitTick (smoothTick quarticTick (tickLine a)) ∧
    ∀ x, |smoothTick quarticTick (tickLine a) x - tickLine a x| ≤ 1/64 :=
  smooth_tick_bounds quarticTick (tickLine_nonexpanding step)

end
end PhaseScan

#print axioms PhaseScan.tick_mass
#print axioms PhaseScan.tick_mean_mono
#print axioms PhaseScan.quartic_tick_bounds
