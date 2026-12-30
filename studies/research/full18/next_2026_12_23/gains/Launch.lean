import Optic

namespace PhaseScan
open Real

/-- The source propagated to the nominal exit plane, before any kick. -/
theorem snell_p_bound {x y qx qy d : ℝ} (sx : |x| ≤ 5) (sy : |y| ≤ 5)
    (qle : qx^2+qy^2 ≤ (0.05 : ℝ)^2) (dlo : 0 ≤ d) (dhi : d ≤ 45/0.998) :
    (x+d*qx)^2+(y+d*qy)^2 ≤ (9.4 : ℝ)^2 := by
  have hv : x^2+y^2 ≤ 50 := by
    nlinarith only [abs_le.mp sx,abs_le.mp sy]
  have hp := mul_le_mul hv qle (by positivity) (by norm_num)
  have hc : x*qx+y*qy ≤ 0.354 := by
    nlinarith only [hp,sq_nonneg (x*qy-y*qx)]
  have hd := mul_le_mul_of_nonneg_left hc dlo
  have hq := mul_le_mul ((pow_le_pow_left₀ dlo dhi) 2) qle (by positivity) (by positivity)
  linarith only [hv,hd,dhi,hq]

/-- The December polynomial cap on the squared slope bounds its nonnegative root. -/
theorem snell_r_bound {r : ℝ} (hs : r^2 ≤ 1)
    (cap : 4 ≤ 5*(1-r^2)^2) : r ≤ 0.325 := by
  have hu : r^2 ≤ (0.325:ℝ)^2 := by
    by_contra! h
    have hn := pow_le_pow_left₀ (sub_nonneg.mpr hs)
      (sub_le_sub_left h.le (1:ℝ)) 2
    linarith only [hn,cap]
  nlinarith only [hu]

/-- Normalization of a two-slope launch does not increase the transverse norm. -/
theorem snell_q_bound {tx ty z : ℝ} (hx : |tx| ≤ 0.0352) (hy : |ty| ≤ 0.0352)
    (hz : z^2 * (1 + (tx^2 + ty^2)) = 1) :
    (tx*z)^2 + (ty*z)^2 ≤ (0.05:ℝ)^2 := by
  have ht : tx^2 + ty^2 ≤ (0.05:ℝ)^2 := by
    nlinarith only [abs_le.mp hx,abs_le.mp hy]
  have hs : z^2 ≤ 1 := by
    nlinarith only [hz,sq_nonneg z,sq_nonneg tx,sq_nonneg ty,
      mul_nonneg (sq_nonneg z) (add_nonneg (sq_nonneg tx) (sq_nonneg ty))]
  have h := mul_le_mul ht hs (sq_nonneg z) (by norm_num)
  linarith only [h]

end PhaseScan

#print axioms PhaseScan.snell_p_bound
#print axioms PhaseScan.snell_r_bound
#print axioms PhaseScan.snell_q_bound
