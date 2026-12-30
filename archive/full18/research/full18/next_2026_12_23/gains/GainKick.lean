import SnellMargins
import GainJet

/- Differentiate the stable quotient for K, using the exact cancellation in
   K' = K r c' / S. Bounding the terms before cancellation loses the margin. -/
namespace PhaseScan
open Real
variable {o : Optic}

theorem gain_c (p : o.Prior) : G2 o.c 0.05 0.05 0.05 :=
  G2.linear (by norm_num) p.qle

private theorem i_upper (p : o.Prior) (t : ℝ) : |o.I t| ≤ 1.56625 := by
  have hu : o.h ≤ 1.55 := by
    unfold Optic.h
    apply Real.sqrt_le_iff.mpr
    constructor
    · norm_num
    · nlinarith only [p.npos,p.nle,sq_nonneg o.qx,sq_nonneg o.qy]
  have hr : |o.r| ≤ 0.325 := by rw [abs_of_pos p.rpos]; exact p.rle
  have hc := gain_mul_le hr ((gain_c p).val t)
  rw [abs_of_pos (snell_incidence_pos p t),Optic.I]
  linarith only [hu, abs_le.mp hc]

private theorem i_deriv (p : o.Prior) (t : ℝ) :
    HasDerivAt o.I (-(o.r * deriv o.c t)) t :=
  (((gain_c p).hd t).const_mul o.r).const_sub o.h

private theorem s_deriv (p : o.Prior) (t : ℝ) :
    HasDerivAt o.S (o.I t * (-(o.r * deriv o.c t)) * (o.S t)⁻¹) t := by
  have hs : 0 < o.S t := by linarith only [(snell_margins p).Slo t]
  have hu : 0 < o.I t ^ 2 - (1 + o.r^2)*(o.n^2 - 1) := Real.sqrt_pos.mp hs
  have h := (((i_deriv p t).pow 2).sub_const ((1 + o.r^2)*(o.n^2 - 1))).sqrt hu.ne'
  convert h using 1 <;> try rfl
  dsimp [Optic.S]
  norm_num
  rw [div_eq_mul_inv, mul_inv_rev]
  ring

private theorem s_one (p : o.Prior) :
    G1 o.S 2 (1.56625 * (0.325 * 0.05) * (0.89)⁻¹) := by
  have hm := snell_margins p
  refine G1.build (d := fun t => o.I t * (-(o.r * deriv o.c t)) * (o.S t)⁻¹)
    ?_ (s_deriv p) ?_ ?_
  · intro t
    unfold Optic.S Optic.I
    rw [(gain_c p).per]
  · intro t
    have h := snell_discriminant p t
    have i : o.I t ^ 2 ≤ (1.56625:ℝ)^2 := by
      simpa only [sq_abs] using pow_le_pow_left₀ (abs_nonneg _) (i_upper p t) 2
    have hpos : 0 ≤ (1+o.r^2)*(o.n^2-1) :=
      mul_nonneg (by positivity) (by nlinarith only [p.npos])
    rw [abs_le]
    constructor <;> nlinarith only [h,i,hpos]
  · intro t
    have hr : |o.r| ≤ 0.325 := by rw [abs_of_pos p.rpos]; exact p.rle
    exact gain_mul_le (gain_mul_le (i_upper p t)
      (by rw [abs_neg]; exact gain_mul_le hr ((gain_c p).one t)))
      (gain_recip_le (by norm_num) (hm.Slo t))

theorem gain_kick_deriv (p : o.Prior) (t : ℝ) :
    HasDerivAt o.K (o.K t * (o.r * deriv o.c t) * (o.S t)⁻¹) t := by
  have hs : 0 < o.S t := by linarith only [(snell_margins p).Slo t]
  have hi : 0 < o.I t + o.S t := add_pos (snell_incidence_pos p t) hs
  have h := (hasDerivAt_const t (o.n+1)).div ((i_deriv p t).add (s_deriv p t)) hi.ne'
  convert h using 1 <;> try rfl
  dsimp [Optic.K]
  field_simp
  ring

theorem gain_kick (p : o.Prior) : G2 o.K 1.051 0.0191897 0.0201566 := by
  have hm := snell_margins p
  have hper (t) : o.K (t+2*π) = o.K t := by
    unfold Optic.K Optic.I
    rw [(gain_c p).per, (s_one p).per]
  have hval (t) : |o.K t| ≤ 1.051 := by
    rw [abs_of_pos (by linarith only [hm.Klo t] : 0 < o.K t)]
    exact hm.Khi t
  have hr : |o.r| ≤ 0.325 := by rw [abs_of_pos p.rpos]; exact p.rle
  have hc := (gain_c p).df.scale hr
  have hi := (s_one p).recip (by norm_num : (0:ℝ) < 0.89) hm.Slo
  have hk : G1 o.K 1.051 (1.051 * (0.325 * 0.05) * (0.89)⁻¹) :=
    G1.build (d := fun t => o.K t * (o.r * deriv o.c t) * (o.S t)⁻¹)
      hper (gain_kick_deriv p) hval
      (fun t => gain_mul_le (gain_mul_le (hval t) (hc.val t)) (hi.val t))
  exact G2.build (d := fun t => o.K t * (o.r * deriv o.c t) * (o.S t)⁻¹)
    hper (gain_kick_deriv p) hval
    (((hk.mul hc).mul hi).adjust (by norm_num) (by norm_num))

end PhaseScan

#print axioms PhaseScan.gain_c
#print axioms PhaseScan.gain_kick_deriv
#print axioms PhaseScan.gain_kick
