import GlassBounds

/-! Uniform estimates for the physical transfer. The identity h-k=z gives
  4 z k ≤ h², avoiding separate bounds for the refractive kick. -/
namespace PhaseScan
open Real
noncomputable section

theorem snell_angular_floor {a : Glass} {q : XY} {t M Z : ℝ}
    (ha : a.admissible) (g : Guarded a q t)
    (hM : len (a.out q t) ≤ M) (hz : Z ≤ a.z q t) :
    Z - 0.325*M ≤ √(a.disc q t) := by
  rw [← g.2.2.2.2.2.2]
  have h := dp_bound (face a.r t) (a.out q t)
  rw [face_len ha.2.2.1] at h
  exact sub_le_sub hz (h.trans (mul_le_mul ha.2.2.2 hM (len_nonneg _) (by norm_num)))

theorem snell_gain_direct {a : Glass} {x : BeamState} {t M Z S η : ℝ}
    (g : Guarded a x.q t) (hm : len x.q ≤ M)
    (hZ : 0 < Z) (hz : Z ≤ a.z x.q t)
    (hS : 0 < S) (hs : S ≤ √(a.disc x.q t))
    (hp : 0 < 1-M^2/(16*Z*S)) (he : η ≤ (1-M^2/(16*Z*S))^2) :
    0 < 1 - a.k x.q t * ‖a.W x‖ ^ 2 / (4 * √(a.disc x.q t)) ∧
    η ≤ (1 - a.k x.q t * ‖a.W x‖ ^ 2 / (4 * √(a.disc x.q t))) ^ 2 := by
  have hh : 0 < a.h x.q := Real.sqrt_pos.mpr (sub_pos.mpr g.1)
  have hk := g.2.2.2.2.1
  have hs' := hS.trans_le hs
  have hc : 4*Z*a.k x.q t ≤ (a.h x.q)^2 := by
    unfold Glass.z at hz
    nlinarith only [sq_nonneg (a.h x.q-2*a.k x.q t),mul_le_mul_of_nonneg_right hz hk]
  have h : a.k x.q t * ‖a.W x‖ ^ 2 ≤ M^2/(4*Z) := by
    rw [Glass.W,norm_smul,cv_len,Real.norm_eq_abs,abs_of_pos (by positivity)]
    field_simp
    nlinarith only [mul_le_mul_of_nonneg_right hc (sq_nonneg (len x.q)),
      mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (len_nonneg _) hm 2) (sq_nonneg (a.h x.q))]
  have d : a.k x.q t * ‖a.W x‖ ^ 2 / (4 * √(a.disc x.q t)) ≤ M^2/(16*Z*S) := by
    have ha : M^2/(16*Z*S) = (M^2/(4*Z))/(4*S) := by ring
    rw [ha]
    exact div_le_div₀ (by positivity) h (by positivity) (by linarith only [hs])
  have p := sub_le_sub_left d 1
  exact ⟨hp.trans_le p,he.trans (pow_le_pow_left₀ hp.le p 2)⟩

theorem snell_quadratic_budget {q : XY} {Z M : ℝ}
    (h : len q ≤ M) (b : Z^2+M^2 ≤ 1) : Z^2+len q^2 ≤ 1 :=
  (add_le_add (le_refl _) (pow_le_pow_left₀ (len_nonneg _) h 2)).trans b

theorem signed_pair_chain {p₁ p₂ p₃ x y z : ℝ} (hx : 0 ≤ x) (hy : 0 ≤ y)
    (h₂ : SnellTransfer p₁ p₂ x y 0.971 0.895 0.974 (-0.95) 7.47 0.5)
    (h₃ : SnellTransfer p₂ p₃ y z 0.895 0.720 0.817 (-4.84) 12 20) :
    (-2.3*x < p₁ → 0 < p₃) ∧ (-9.3*y < p₂ → 0 < p₃) := by
  constructor
  · intro a
    linarith only [a,hx,snell_two_transfers hx h₂ h₃]
  · intro a
    linarith only [a,hy,snell_last_transfer hy h₃]

end
end PhaseScan

#print axioms PhaseScan.snell_angular_floor
#print axioms PhaseScan.snell_gain_direct
#print axioms PhaseScan.snell_quadratic_budget
#print axioms PhaseScan.signed_pair_chain
