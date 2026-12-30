import Optic

/- Uniform bounds over the entire turn. The affine minorant 1.0008 n - 0.0021
   of the axial momentum lets us bound the discriminant directly, before
   rationalizing the transmitted momentum. -/
namespace PhaseScan
open Real
variable {o : Optic}

private theorem axial_sq {m : ℝ} (p : o.Prior) (hm : 1 ≤ m) :
    o.H m ^ 2 = m^2 - (o.qx^2 + o.qy^2) := by
  exact Real.sq_sqrt (by nlinarith only [hm,p.qle])

private theorem glass_bounds (p : o.Prior) :
    1.0008*o.n - 0.0021 ≤ o.h ∧ o.h ≤ o.n := by
  have hsq : o.h ^ 2 = o.n ^ 2 - (o.qx^2 + o.qy^2) := axial_sq p p.npos.le
  have hn : 0 ≤ (o.n - 1) * (1.55 - o.n) :=
    mul_nonneg (sub_nonneg.mpr p.npos.le) (sub_nonneg.mpr p.nle)
  have ha : (1.0008*o.n - 0.0021)^2 ≤ o.h ^ 2 := by
    linarith only [hsq, p.qle, hn, p.npos]
  have hh : 0 ≤ o.h := Real.sqrt_nonneg _
  constructor
  · nlinarith only [ha, hh]
  · nlinarith only [hsq, p.npos, sq_nonneg o.qx, sq_nonneg o.qy]

private theorem dot_bounds (p : o.Prior) (t : ℝ) : |o.c t| ≤ 0.05 := by
  have eq : o.c t ^ 2 + (o.qy*cos t-o.qx*sin t)^2 =
      (o.qx^2+o.qy^2)*(cos t^2+sin t^2) := by unfold Optic.c; ring
  rw [cos_sq_add_sin_sq,mul_one] at eq
  rw [abs_le]
  constructor <;> nlinarith only [eq,p.qle,sq_nonneg (o.qy*cos t-o.qx*sin t)]

private theorem incidence_bounds (p : o.Prior) (t : ℝ) :
    1.0008*o.n - 0.01835 ≤ o.I t ∧ o.I t ≤ o.n + 0.01625 := by
  have hrc : |o.r*o.c t| ≤ 0.325*0.05 := by
    rw [abs_mul, abs_of_pos p.rpos]
    exact mul_le_mul p.rle (dot_bounds p t) (abs_nonneg _) (by norm_num)
  unfold Optic.I
  constructor <;> linarith only [glass_bounds p,abs_le.mp hrc]

theorem snell_incidence_pos (p : o.Prior) (t : ℝ) : 0 < o.I t := by
  linarith only [incidence_bounds p t, p.npos]

private theorem slope_sq (p : o.Prior) : o.r^2 ≤ (0.325 : ℝ)^2 := by
  nlinarith only [p.rpos,p.rle]

private theorem discrim_bounds (p : o.Prior) (t : ℝ) :
    (0.89 : ℝ)^2 ≤ o.I t ^ 2 - (1+o.r^2)*(o.n^2-1) ∧
      o.I t ^ 2 - (1+o.r^2)*(o.n^2-1) ≤ (1.026 : ℝ)^2 := by
  have hn : 0 ≤ o.n^2-1 := by nlinarith only [p.npos]
  have hu : o.n^2-1 ≤ (1.55:ℝ)^2-1 := by nlinarith only [p.npos,p.nle]
  have hp := mul_le_mul (slope_sq p) hu hn (sq_nonneg _)
  have hlo : o.n - 0.01755 ≤ o.I t := by linarith only [incidence_bounds p t,p.npos]
  have ha : (o.n - 0.01755)^2 ≤ o.I t ^ 2 :=
    pow_le_pow_left₀ (by linarith only [p.npos]) hlo 2
  have hb := pow_le_pow_left₀ (snell_incidence_pos p t).le (incidence_bounds p t).2 2
  constructor
  · linarith only [hp,ha,p.nle]
  · linarith only [hb,mul_nonneg (sq_nonneg o.r) hn,p.nle]

theorem snell_discriminant (p : o.Prior) (t : ℝ) :
    o.S t ^ 2 = o.I t ^ 2 - (1+o.r^2)*(o.n^2-1) :=
  Real.sq_sqrt (by linarith only [(discrim_bounds p t).1])

private theorem root_bounds (p : o.Prior) (t : ℝ) :
    0.89 ≤ o.S t ∧ o.S t ≤ 1.026 := by
  have hs : 0 ≤ o.S t := Real.sqrt_nonneg _
  constructor <;> nlinarith only [hs,snell_discriminant p t,discrim_bounds p t]

private theorem kick_bounds (p : o.Prior) (t : ℝ) :
    0.97 ≤ o.K t ∧ o.K t ≤ 1.051 := by
  have hpos : 0 < o.I t + o.S t := add_pos_of_pos_of_nonneg (snell_incidence_pos p t)
    (Real.sqrt_nonneg _)
  unfold Optic.K
  constructor
  · apply (le_div_iff₀ hpos).mpr
    linarith only [p.npos,(incidence_bounds p t).2,(root_bounds p t).2]
  · apply (div_le_iff₀ hpos).mpr
    have hr := mul_le_mul_of_nonneg_right (slope_sq p) (sub_nonneg.mpr p.npos.le)
    have hcmp : 0 ≤ 2*1.051*o.I t - (o.n+1) - 1.051^2*(1+o.r^2)*(o.n-1) := by
      linarith only [hr,(incidence_bounds p t).1,p.nle]
    have hmul := mul_nonneg (show 0 ≤ o.n+1 by linarith only [p.npos]) hcmp
    have hsq : (o.n+1-1.051*o.I t)^2 ≤ (1.051*o.S t)^2 := by
      linarith only [hmul,snell_discriminant p t]
    have hs : 0 ≤ 1.051*o.S t := by linarith only [(root_bounds p t).1]
    have hle : o.n+1-1.051*o.I t ≤ 1.051*o.S t := by nlinarith only [hsq,hs]
    linarith only [hle]

theorem snell_transverse_change (o : Optic) (t : ℝ) :
    (o.qx+o.b t*cos t)^2 + (o.qy+o.b t*sin t)^2 =
      o.qx^2+o.qy^2 + o.b t*(2*o.c t+o.b t) := by
  unfold Optic.c
  linarith only [congrArg (fun x : ℝ => o.b t ^ 2*x) (cos_sq_add_sin_sq t)]

private theorem transmitted_bound (p : o.Prior) {m : ℝ} (hm : 1 ≤ m) (t : ℝ) :
    (0.971 : ℝ)^2 ≤ m^2 - ((o.qx+o.b t*cos t)^2 + (o.qy+o.b t*sin t)^2) := by
  have hn : 0 ≤ o.n-1 := sub_nonneg.mpr p.npos.le
  have hk : 0 ≤ o.K t := by linarith only [(kick_bounds p t).1]
  have hb : 0 ≤ o.b t := mul_nonneg (mul_nonneg p.rpos.le hn) hk
  have hb' : o.b t ≤ 0.325*0.55*1.051 := by
    apply mul_le_mul _ (kick_bounds p t).2 hk (by norm_num)
    exact mul_le_mul p.rle (by linarith only [p.nle]) hn (by norm_num)
  have hd : 2*o.c t + o.b t ≤ 2*0.05 + 0.325*0.55*1.051 := by
    linarith only [hb', abs_le.mp (dot_bounds p t)]
  have hc := mul_le_mul_of_nonneg_left hd hb
  rw [snell_transverse_change]
  nlinarith only [hc,hb',hm,p.qle]

theorem snell_transmitted_sq (p : o.Prior) {m : ℝ} (hm : 1 ≤ m) (t : ℝ) :
    o.Z m t ^ 2 = m^2 - ((o.qx+o.b t*cos t)^2 + (o.qy+o.b t*sin t)^2) :=
  Real.sq_sqrt (by linarith only [transmitted_bound p hm t])

theorem snell_margins (p : o.Prior) : o.Margins where
  Klo t := (kick_bounds p t).1
  Khi t := (kick_bounds p t).2
  Slo t := (root_bounds p t).1
  hlo := by linarith only [(glass_bounds p).1,p.npos]
  Zlo m hm t := by
    have hz : 0 ≤ o.Z m t := Real.sqrt_nonneg _
    nlinarith only [hz, snell_transmitted_sq p hm t, transmitted_bound p hm t]
  Hlo m hm := by
    have hh : 0 ≤ o.H m := Real.sqrt_nonneg _
    nlinarith only [hh,axial_sq p hm,p.qle,hm]
  Zair t := by
    nlinarith only [snell_transmitted_sq p (le_refl 1) t,
      sq_nonneg (o.qx+o.b t*cos t),sq_nonneg (o.qy+o.b t*sin t)]

end PhaseScan

#print axioms PhaseScan.snell_incidence_pos
#print axioms PhaseScan.snell_discriminant
#print axioms PhaseScan.snell_transverse_change
#print axioms PhaseScan.snell_transmitted_sq
#print axioms PhaseScan.snell_margins
