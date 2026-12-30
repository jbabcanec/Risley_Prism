import PhysicalFoldQuadratic
noncomputable section
open Filter Topology
namespace Wedge.Fold.Physical
set_option maxHeartbeats 1800000

theorem line_coefficients {F : Full → Coord} {P : Series} {x : Full}
    (h : HasFPowerSeriesAt F P x) (v : Full) (i : Idx) :
    HasDerivAt (fun r : ℝ => F (x + r • v) i) ((P 1 (fun _ => v)) i) 0 ∧
    HasDerivAt (deriv (fun r : ℝ => F (x + r • v) i)) (2 * (P 2 (fun _ => v)) i) 0 := by
  let g : ℝ → Full := fun r => x + r • v
  have g0 : g 0 = x := by simp [g]
  have dg (s : ℝ) : HasDerivAt g v s := by
    have d := (hasDerivAt_const s x).fun_add ((hasDerivAt_id' s).smul_const v)
    rw [one_smul,zero_add] at d
    exact d
  let πi : Coord →L[ℝ] ℝ := ContinuousLinearMap.proj i
  let ev : (Full →L[ℝ] Coord) →L[ℝ] ℝ :=
    πi.comp (ContinuousLinearMap.apply ℝ Coord v)
  have eq : deriv (fun r => F (g r) i) =ᶠ[𝓝 (0:ℝ)]
      fun r => ev (fderiv ℝ F (g r)) := by
    have tg : Tendsto g (𝓝 0) (𝓝 x) := g0 ▸ (dg 0).continuousAt.tendsto
    filter_upwards [tg.eventually h.analyticAt.eventually_analyticAt] with s hs
    have d := hs.differentiableAt.hasFDerivAt.comp_hasDerivAt s (dg s)
    exact (πi.hasFDerivAt.comp_hasDerivAt s d).deriv
  obtain ⟨r,hr⟩ := h
  have p : HasFPowerSeriesAt F P (g 0) := g0.symm ▸ hr.hasFPowerSeriesAt
  constructor
  · exact πi.hasFDerivAt.comp_hasDerivAt _ (p.hasFDerivAt.comp_hasDerivAt _ (dg 0))
  · have q : HasFPowerSeriesAt (fderiv ℝ F) P.derivSeries (g 0) :=
      g0.symm ▸ hr.fderiv.hasFPowerSeriesAt
    have d := ev.hasFDerivAt.comp_hasDerivAt _ (q.hasFDerivAt.comp_hasDerivAt _ (dg 0))
    have e : ((P.derivSeries 1 (fun _ => v)) v) i = 2 * (P 2 (fun _ => v)) i := by
      rw [P.derivSeries_apply_diag]
      simp [two_smul,two_mul]
    rw [← e]
    exact d.congr_of_eventuallyEq eq

theorem spatial_coefficients {F : Full → Coord} {P : Series} {t : ℝ}
    (h : HasFPowerSeriesAt F P (center t)) (v : Coord) (i : Idx) :
    HasDerivAt (fun r : ℝ => F (0,point t + r • v) i)
      ((P 1 (fun _ => liftDir v)) i) 0 ∧
    HasDerivAt (deriv (fun r : ℝ => F (0,point t + r • v) i))
      (2 * (P 2 (fun _ => liftDir v)) i) 0 := by
  have e (r : ℝ) : center t + r • liftDir v = (0,point t + r • v) := by
    ext <;> simp [center,liftDir]
  simpa only [e] using line_coefficients h (liftDir v) i

#print axioms line_coefficients
#print axioms spatial_coefficients
end Wedge.Fold.Physical
