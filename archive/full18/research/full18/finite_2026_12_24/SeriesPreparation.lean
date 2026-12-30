import FactorNormalize
import PolyPrepared
import SeriesScale
import SeriesEigen
import SeriesOperator

/-! A local monic polynomial with the same real zero set. -/
noncomputable section
namespace Wedge.Prepare
open Filter Topology Set
set_option maxHeartbeats 1200000
set_option maxRecDepth 4000

theorem preparation : Wedge.Local.Preparation := by
  intro E _ _ _ p f a h
  obtain ⟨m,g,ag,hv,eq⟩ := normalize a h
  obtain ⟨F,aF,e⟩ := analytic_lift ag
  obtain ⟨r,B,nr,ab,bp,be⟩ := select_scale (p:=p) (g:=g) aF e m hv
  obtain ⟨c,ac,hc⟩ := polynomial_of_shift m B ab bp
    (fun z => (r^m)⁻¹ * g (z.1 - p,r * z.2)) be
  refine ⟨r,m,c,nr,ac,?_⟩
  have t : Tendsto (fun z : E × ℝ => (z.1,r * z.2)) (𝓝 (p,0)) (𝓝 (p,0)) := by
    have ct : Continuous (fun z : E × ℝ => (z.1,r * z.2)) := by fun_prop
    simpa only [mul_zero] using ct.tendsto (p,0)
  filter_upwards [t.eventually eq,hc] with z ez cz
  exact ez.trans ((mul_eq_zero.trans (or_iff_right (inv_ne_zero (pow_ne_zero m nr)))).symm.trans cz)

#print axioms preparation
end Wedge.Prepare
