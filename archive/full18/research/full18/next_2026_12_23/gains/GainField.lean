import GainKick

namespace PhaseScan
open Real
variable {o : Optic}

private theorem unit_jet : G2 (fun _ => 1) 1 0 0 := G2.const (by norm_num)

theorem gain_shift (p : o.Prior) : G2 o.L 9.5555896 9.7137544 10.0353200 := by
  have hr : |o.r| ≤ 0.325 := by rw [abs_of_pos p.rpos]; exact p.rle
  have hq := gain_mul_le hr (gain_recip_le (by norm_num) (snell_margins p).hlo)
  have hden := unit_jet.add ((gain_c p).scale hq).neg
  have hlow (t : ℝ) :
      1 - 0.325*(0.998:ℝ)⁻¹*0.05 ≤ 1 + -(o.r*o.h⁻¹*o.c t) := by
    have hu := (abs_le.mp (gain_mul_le hq ((gain_c p).val t))).2
    linarith only [hu]
  have hd := hden.recip (by norm_num : (0:ℝ) < 1 - 0.325*(0.998:ℝ)⁻¹*0.05) hlow
  have hp := G2.linear (by norm_num) p.ple
  apply G2.change ((hp.mul hd).adjust (by norm_num) (by norm_num) (by norm_num))
  intro t
  unfold Optic.L
  simp only [div_eq_mul_inv,sub_eq_add_neg]
  ring

theorem gain_weight (p : o.Prior) : G2 o.w 1.1552784 0.1578486 0.1630740 := by
  have hr : |o.r| ≤ 0.325 := by rw [abs_of_pos p.rpos]; exact p.rle
  have hq := gain_mul_le hr (gain_recip_le (by norm_num) p.Ale)
  have hw := unit_jet.add ((gain_shift p).scale hq).neg
  apply G2.change (hw.adjust (by norm_num) (by norm_num) (by norm_num))
  intro t
  unfold Optic.w
  rw [div_eq_mul_inv]
  ring

theorem gain_b (p : o.Prior) : G2 o.b 0.1878663 0.0034302 0.0036030 := by
  have hr : |o.r| ≤ 0.325 := by rw [abs_of_pos p.rpos]; exact p.rle
  have hn : |o.n-1| ≤ 0.55 := by
    rw [abs_le]
    constructor <;> linarith only [p.npos,p.nle]
  exact ((gain_kick p).scale (gain_mul_le hr hn)).adjust (by norm_num) (by norm_num) (by norm_num)

theorem gain_diff (p : o.Prior) :
    G2 (fun t => 2*o.c t+o.b t) 0.2878663 0.1034302 0.1036030 := by
  have hd := ((gain_c p).scale (by norm_num : |(2:ℝ)| ≤ 2)).add (gain_b p)
  exact hd.adjust (by norm_num) (by norm_num) (by norm_num)

theorem gain_change (p : o.Prior) :
    G2 (fun t => o.b t*(2*o.c t+o.b t)) 0.0540804 0.0204185 0.0212103 :=
  ((gain_b p).mul (gain_diff p)).adjust (by norm_num) (by norm_num) (by norm_num)

theorem gain_axial (p : o.Prior) {m : ℝ} (hm : 1 ≤ m) (hu : m ≤ 1.55) :
    G2 (o.Z m) 1.55 0.0105142 0.0110358 := by
  have he (t) : o.Z m t = √(m^2 - (o.qx^2+o.qy^2) - o.b t*(2*o.c t+o.b t)) := by
    unfold Optic.Z
    rw [snell_transverse_change,sub_add_eq_sub_sub]
  have hlo := (snell_margins p).Zlo m hm
  have hhi (t) : o.Z m t ≤ 1.55 := by
    have hz := snell_transmitted_sq p hm t
    nlinarith only [hz,hm,hu,sq_nonneg (o.qx+o.b t*cos t),sq_nonneg (o.qy+o.b t*sin t)]
  simp only [he] at hlo hhi
  have h := (gain_change p).sqrtShift (by norm_num : (0:ℝ) < 0.971) hlo hhi
  exact (h.adjust le_rfl (by norm_num) (by norm_num)).change he

theorem gain_inv_axial (p : o.Prior) {m : ℝ} (hm : 1 ≤ m) (hu : m ≤ 1.55) :
    G2 (fun t => (o.Z m t)⁻¹) 1.0298662 0.0111517 0.0119464 :=
  ((gain_axial p hm hu).recip (by norm_num) ((snell_margins p).Zlo m hm)).adjust
    (by norm_num) (by norm_num) (by norm_num)


theorem gain_secant (p : o.Prior) {m : ℝ} (hm : 1 ≤ m) (hu : m ≤ 1.55) :
    G2 (fun t => (o.D m t)⁻¹) 0.5240885 0.0084736 0.0091073 := by
  have marg := snell_margins p
  have hh := marg.Hlo m hm
  have hsum (t) : (0.971:ℝ)+0.998 ≤ o.Z m t + o.H m := add_le_add (marg.Zlo m hm t) hh
  have hz := ((gain_axial p hm hu).add (G2.const (le_refl |o.H m|))).recip
    (by norm_num : (0:ℝ) < 0.971+0.998) hsum
  have hs := ((gain_inv_axial p hm hu).mul hz).scale (gain_recip_le (by norm_num) hh)
  apply G2.change (hs.adjust (by norm_num) (by norm_num) (by norm_num))
  intro t
  unfold Optic.D
  rw [mul_inv_rev,mul_inv_rev]
  ring

end PhaseScan

#print axioms PhaseScan.gain_shift
#print axioms PhaseScan.gain_weight
#print axioms PhaseScan.gain_b
#print axioms PhaseScan.gain_diff
#print axioms PhaseScan.gain_change
#print axioms PhaseScan.gain_axial
#print axioms PhaseScan.gain_inv_axial
#print axioms PhaseScan.gain_secant
