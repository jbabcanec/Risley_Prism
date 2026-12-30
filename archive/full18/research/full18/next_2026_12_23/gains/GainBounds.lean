import GainField
import OvalBounds

/- Numerical estimates for the normalized one-slot screen formula. All the
   periodicity, first and second derivatives are obtained from Optic.Prior. -/
namespace PhaseScan
open Real
variable {o : Optic}

private theorem gain_plates (p : o.Prior) {u v s : ℝ} {f g : ℝ → ℝ}
    (hf : G2 f u v s) (hg : G2 g u v s) :
    G2 (fun t => o.w₂*f t + o.w₃*g t) (0.3*u) (0.3*v) (0.3*s) := by
  have hw : o.w₂+o.w₃ ≤ 0.3 := by
    refine p.wle.trans ?_
    have h := div_le_div₀ (by norm_num : (0:ℝ) ≤ 6) (le_refl 6) (by norm_num) p.Ale
    exact h.trans (by norm_num)
  have hh {x y : ℝ} (hx : |x| ≤ y) : o.w₂*y+o.w₃*y ≤ 0.3*y := by
    rw [← add_mul]
    exact mul_le_mul_of_nonneg_right hw ((abs_nonneg _).trans hx)
  have hs := (hf.scale (abs_of_nonneg p.w₂pos).le).add (hg.scale (abs_of_nonneg p.w₃pos).le)
  exact hs.adjust (hh (hf.val 0)) (hh (hf.one 0)) (hh (hf.df.one 0))

private theorem gain_g_sum (p : o.Prior) :
    G2 (fun t => o.w t/o.Z 1 t + o.w₂/o.Z o.m₂ t + o.w₃/o.Z o.m₃ t)
      1.4987421 0.1787918 0.1888503 := by
  have ha := (gain_weight p).mul (gain_inv_axial p (le_refl 1) (by norm_num))
  have hp := gain_plates p (gain_inv_axial p p.m₂lo p.m₂hi) (gain_inv_axial p p.m₃lo p.m₃hi)
  apply G2.change ((ha.add hp).adjust (by norm_num) (by norm_num) (by norm_num))
  intro t
  simp only [div_eq_mul_inv,add_assoc]

private theorem gain_j_sum (p : o.Prior) :
    G2 (fun t => o.w t/o.D 1 t + o.w₂/o.D o.m₂ t + o.w₃/o.D o.m₃ t)
      0.7626947 0.0950581 0.1013940 := by
  have ha := (gain_weight p).mul (gain_secant p (le_refl 1) (by norm_num))
  have hp := gain_plates p (gain_secant p p.m₂lo p.m₂hi) (gain_secant p p.m₃lo p.m₃hi)
  apply G2.change ((ha.add hp).adjust (by norm_num) (by norm_num) (by norm_num))
  intro t
  simp only [div_eq_mul_inv,add_assoc]

private theorem gain_correction (p : o.Prior) :
    G2 (fun t => o.L t*(o.n+1)/(o.A*o.h*o.H 1*(o.h+o.H 1)))
      0.6128386 0.6229823 0.6436056 := by
  have h := (snell_margins p).hlo
  have hi := (snell_margins p).Hlo 1 (le_refl 1)
  have hn : |o.n+1| ≤ 2.55 := by
    rw [abs_le]
    constructor <;> linarith only [p.npos,p.nle]
  have hd := gain_mul_le (gain_mul_le (gain_mul_le (gain_recip_le (by norm_num) p.Ale)
    (gain_recip_le (by norm_num) h)) (gain_recip_le (by norm_num) hi))
    (gain_recip_le (by norm_num) (add_le_add h hi))
  have hs := (gain_shift p).scale (gain_mul_le hn hd)
  apply G2.change (hs.adjust (by norm_num) (by norm_num) (by norm_num))
  intro t
  rw [div_eq_mul_inv,mul_inv_rev,mul_inv_rev,mul_inv_rev]
  ring

theorem gain_g (p : o.Prior) : G2 o.g 1.576 0.217 0.236 :=
  ((gain_kick p).mul (gain_g_sum p)).adjust (by norm_num) (by norm_num) (by norm_num)

theorem gain_j (p : o.Prior) : G2 o.j 0.844 0.739 0.787 := by
  have hk : G2 (fun t => o.K t * (2*o.c t+o.b t)) 0.3025475 0.1142293 0.1186588 :=
    ((gain_kick p).mul (gain_diff p)).adjust (by norm_num) (by norm_num) (by norm_num)
  have hj := (hk.mul (gain_j_sum p)).add (gain_correction p).neg
  exact hj.adjust (by norm_num) (by norm_num) (by norm_num)


theorem gain_g_lower (p : o.Prior) (t : ℝ) : 0.819 ≤ o.g t := by
  have hm := snell_margins p
  have hr : |o.r| ≤ 0.325 := by rw [abs_of_pos p.rpos]; exact p.rle
  have ha := gain_recip_le (by norm_num) p.Ale
  have hl := gain_mul_le (gain_mul_le hr ((gain_shift p).val t)) ha
  have hw : 0.8447 ≤ o.w t := by
    rw [Optic.w, div_eq_mul_inv]
    linarith only [abs_le.mp hl]
  have hz (m : ℝ) (hm' : 1 ≤ m) : 0 < o.Z m t := by linarith only [hm.Zlo m hm' t]
  have hw' : 0.8447 ≤ o.w t/o.Z 1 t := by
    rw [le_div_iff₀ (hz 1 (le_refl 1))]
    linarith only [hw,hm.Zair t]
  have hp₂ := div_nonneg p.w₂pos (hz o.m₂ p.m₂lo).le
  have hp₃ := div_nonneg p.w₃pos (hz o.m₃ p.m₃lo).le
  have hsum : 0.8447 ≤ o.w t/o.Z 1 t + o.w₂/o.Z o.m₂ t + o.w₃/o.Z o.m₃ t := by
    linarith only [hw',hp₂,hp₃]
  exact le_trans (by norm_num : (0.819:ℝ) ≤ 0.97*0.8447)
    (mul_le_mul (hm.Klo t) hsum (by norm_num) (by linarith only [hm.Klo t]))

noncomputable def snell_oval_gains {T : Type*} {trace : T → ℝ × ℝ}
    (p : o.Prior) (ox oy scale : ℝ) (hscale : 0 < scale)
    (param : ∀ i, ∃ t : ℝ, 0 ≤ t ∧ t ≤ 2*π ∧
      trace i = (ox+scale*(o.g t*cos t+o.j t*o.qx),oy+scale*(o.g t*sin t+o.j t*o.qy))) :
    OvalGains trace where
  ox := ox
  oy := oy
  scale := scale
  scale_pos := hscale
  qx := o.qx
  qy := o.qy
  qbound := p.qle
  g := o.g
  j := o.j
  gp := deriv o.g
  jp := deriv o.j
  gpp := deriv (deriv o.g)
  jpp := deriv (deriv o.j)
  pg := (gain_g p).per
  pj := (gain_j p).per
  pgp := (gain_g p).df.per
  pjp := (gain_j p).df.per
  dg := (gain_g p).hd
  dj := (gain_j p).hd
  dgp := (gain_g p).df.hd
  djp := (gain_j p).df.hd
  hg := gain_g_lower p
  hgp := (gain_g p).one
  hgpp := (gain_g p).df.one
  hjp := (gain_j p).one
  hjpp := (gain_j p).df.one
  parametrized := param

theorem snell_gain_support {T : Type*} {trace : T → ℝ × ℝ}
    (p : o.Prior) (ox oy scale : ℝ) (hscale : 0 < scale)
    (param : ∀ i, ∃ t : ℝ, 0 ≤ t ∧ t ≤ 2*π ∧
      trace i = (ox+scale*(o.g t*cos t+o.j t*o.qx),oy+scale*(o.g t*sin t+o.j t*o.qy))) :
    ∀ t, ∃ u v : ℝ, u^2+v^2=1 ∧
    ∀ s, (trace s).1*u+(trace s).2*v ≤ (trace t).1*u+(trace t).2*v :=
  oval_gains_supported (snell_oval_gains (trace := trace) p ox oy scale hscale param)

end PhaseScan

#print axioms PhaseScan.gain_g
#print axioms PhaseScan.gain_j
#print axioms PhaseScan.gain_g_lower
#print axioms PhaseScan.snell_gain_support
