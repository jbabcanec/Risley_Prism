import Launch

/- The SMT guard uses the real part of (1+i t)^45 in Horner form.
   The degree-44 coefficients are the signed even binomial coefficients. -/
namespace PhaseScan
noncomputable section

private def launchPair (u a b t : ℝ) : ℝ := -a + u*(b + u*t)

private def launchTail (u : ℝ) : ℝ :=
  launchPair u 3190187286 28760021745 (
  launchPair u 166871334960 646626422970 (
  launchPair u 1715884494940 3169870830126 (
  launchPair u 4116715363800 3773655750150 (
  launchPair u 2438362177020 1103068603890 (
  launchPair u 344867425584 73006209045 (
  launchPair u 10150595910 886163135 (
  launchPair u 45379620 1221759 (
  launchPair u 14190 45 0))))))))

def launch45 (u : ℝ) : ℝ :=
  1 + u*(-990 + u*(148995 + u*(-8145060 + u*(215553195 + u*launchTail u))))

private theorem launch_pair_neg {u a b t : ℝ}
    (lo : 0 ≤ u) (hi : u ≤ 1/625) (hp : 0 ≤ b) (hc : (1/625)*b ≤ a) (ht : t ≤ 0) :
    launchPair u a b t ≤ 0 := by
  have hv : b + u*t ≤ b := add_le_of_nonpos_right (mul_nonpos_of_nonneg_of_nonpos lo ht)
  have h := (mul_le_mul_of_nonneg_left hv lo).trans
    ((mul_le_mul_of_nonneg_right hi hp).trans hc)
  unfold launchPair
  linarith only [h]

private theorem launch_tail_nonpos {u : ℝ} (lo : 0 ≤ u) (hi : u ≤ 1/625) :
    launchTail u ≤ 0 := by
  unfold launchTail
  iterate 9 refine launch_pair_neg lo hi (by norm_num) (by norm_num) ?_
  exact le_refl 0

theorem snell_launch_guard {t : ℝ} (ht : t^2 ≤ 1/625)
    (hg : 0 ≤ launch45 (t^2)) : |t| ≤ 0.0352 := by
  have hx : t^2 ≤ (0.0352:ℝ)^2 := by
    by_contra! hm
    set u := t^2
    have lo : 0 ≤ u := sq_nonneg t
    have h₁ : 215553195 + u*launchTail u ≤ 215553195 :=
      add_le_of_nonpos_right (mul_nonpos_of_nonneg_of_nonpos lo (launch_tail_nonpos lo ht))
    have h₂ : -8145060 + u*(215553195 + u*launchTail u) ≤ -7800000 := by
      linarith only [ht,mul_le_mul_of_nonneg_left h₁ lo]
    have h₃ : 148995 + u*(-8145060 + u*(215553195 + u*launchTail u)) ≤ 139340 := by
      linarith only [hm,mul_le_mul_of_nonneg_left h₂ lo]
    have h₄ := mul_le_mul_of_nonneg_left (add_le_add_right
      (mul_le_mul_of_nonneg_left h₃ lo) (-990:ℝ)) lo
    have h₅ := mul_nonpos_of_nonneg_of_nonpos (sub_nonneg.mpr hm.le) (sub_nonpos.mpr ht)
    unfold launch45 at hg
    linarith only [hm,h₄,h₅,hg]
  rw [abs_le]
  constructor <;> nlinarith only [hx]

end
end PhaseScan

#print axioms PhaseScan.snell_launch_guard
