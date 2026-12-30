import GlassBounds
import SnellDerivative

/-!
Connect the real derivatives of SnellDerivative to the signed pairing
estimates in Pairing by the Euclidean embedding from GlassBounds.
-/
namespace PhaseScan
open Real
open scoped RealInnerProductSpace
noncomputable section

private theorem cv_add (p q : XY) : cv (p + q) = cv p + cv q := rfl
private theorem cv_sub (p q : XY) : cv (p - q) = cv p - cv q := rfl

private theorem cv_smul (s : ℝ) (v : XY) : cv (s • v) = s • cv v := by
  apply Complex.ext <;> simp [cv]

theorem cv_slopeD (q : XY) (h : ℝ) (T : XY) :
    cv (raySlopeD q h T) = snellSlope (cv q) h (cv T) := by
  rw [raySlopeD, cv_add, cv_smul, cv_smul, snellSlope, cv_inner]

theorem cv_frame (t : ℝ) :
    ⟪cv (radial t), cv (radial t)⟫ = 1 ∧
    ⟪cv (faceTangent t), cv (faceTangent t)⟫ = 1 ∧
    ⟪cv (radial t), cv (faceTangent t)⟫ = 0 := by
  simp only [cv_inner, dp, radial, faceTangent]
  refine ⟨?_, ?_, ?_⟩ <;> linarith only [Real.sin_sq_add_cos_sq t]

private theorem cv_face (r t : ℝ) : cv (face r t) = r • cv (radial t) :=
  cv_smul r (radial t)

private theorem cv_B (a : Glass) (x : BeamState) (t : ℝ) :
    cv (a.faceB x.q t) = a.W x + a.r • cv (radial t) := by
  rw [Glass.faceB, cv_add, cv_face, raySlope, cv_smul, Glass.W]

private theorem cv_out (a : Glass) (q : XY) (t : ℝ) :
    cv (a.out q t) = cv q + (a.r * a.k q t) • cv (radial t) := by
  rw [Glass.out, cv_step, cv_face, smul_smul, mul_comm]

theorem cv_denominator {a : Glass} {x : BeamState} {t : ℝ} (g : Guarded a x.q t) :
    √(a.disc x.q t) + a.r * a.k x.q t * ⟪a.W x + a.r • cv (radial t), cv (radial t)⟫ =
      a.z x.q t * a.D x.q t := by
  have hh : 0 < a.h x.q := Real.sqrt_pos.mpr (sub_pos.mpr g.1)
  have hd : a.D x.q t = 1 - a.r * ((1 / a.h x.q) * ⟪cv (radial t), cv x.q⟫) := by
    rw [Glass.D, ← cv_inner, cv_face, raySlope, cv_smul, real_inner_smul_left,
      real_inner_smul_right]
  rw [← g.2.2.2.2.2.2, ← cv_inner, cv_face, cv_out, hd, Glass.W, Glass.z,
    inner_add_left, real_inner_smul_left, real_inner_smul_left, real_inner_smul_left,
    inner_add_right, real_inner_smul_right, (cv_frame t).1, real_inner_comm (cv (radial t)) (cv x.q)]
  field_simp
  ring

theorem cv_propT (a : Glass) (x : BeamState) (t : ℝ) (T : XY) :
    cv (a.propT x.q t T) = cv T +
      (a.r * a.k x.q t / √(a.disc x.q t) * ⟪a.W x + a.r • cv (radial t), cv T⟫) •
        cv (radial t) := by
  rw [Glass.propT, cv_add, cv_smul, ← cv_B, cv_inner]

theorem cv_propP (a : Glass) (x : BeamState) (t : ℝ) (P T : XY) :
    let L := a.travel x t
    let X := cv P + L • snellSlope (cv x.q) (a.h x.q) (cv T)
    let z := a.z x.q t
    cv (a.propP x t P T) =
      (X - (a.r * a.k x.q t / (z * a.D x.q t) * ⟪cv (radial t), X⟫) •
        (a.W x + a.r • cv (radial t))) +
      (3 + a.G - L) • snellSlope (cv (a.out x.q t)) z (cv (a.propT x.q t T)) := by
  have hx : cv (a.preShift x t P T) = cv P + a.travel x t • snellSlope (cv x.q) (a.h x.q) (cv T) := by
    rw [Glass.preShift, cv_add, cv_smul, cv_slopeD]
  dsimp only [Glass.propP]
  rw [cv_add, cv_sub, cv_smul, cv_smul, cv_slopeD, cv_B, ← hx, cv_inner]

/-- Instantiate the transfer theorem with the differentiated Glass.trace. -/
theorem cv_signed_transfer {a : Glass} {x : BeamState} {t : ℝ} (P T : XY)
    (g : Guarded a x.q t) {Z Z' η lo hi Gmin : ℝ}
    (hZ : 0 < Z) (hzh : Z ≤ a.h x.q) (hN : a.h x.q ≤ 1.55)
    (hq : Z ^ 2 + len x.q ^ 2 ≤ 1)
    (hZ' : 0 < Z') (hz : Z' ≤ a.z x.q t) (hz1 : a.z x.q t ≤ 1)
    (hQ : Z' ^ 2 + len (a.out x.q t) ^ 2 ≤ 1)
    (hlo : lo ≤ a.travel x t) (hhi : a.travel x t ≤ hi) (hG : Gmin ≤ a.G)
    (hc : 0 < 1 - a.k x.q t * ‖a.W x‖ ^ 2 / (4 * √(a.disc x.q t)))
    (hη : η ≤ (1 - a.k x.q t * ‖a.W x‖ ^ 2 / (4 * √(a.disc x.q t))) ^ 2) :
    SnellTransfer (dp P T) (dp (a.propP x t P T) (a.propT x.q t T)) (len T ^ 2)
      (len (a.propT x.q t T) ^ 2) Z Z' η lo hi Gmin := by
  have hh := hZ.trans_le hzh
  have hD : a.D x.q t = a.inc x.q t / a.h x.q := by
    rw [Glass.D, Glass.inc, raySlope, ← cv_inner, cv_smul,
      real_inner_smul_right, cv_inner, sub_div, div_self hh.ne']
    ring
  have hzD : 0 < a.z x.q t * a.D x.q t := by
    rw [hD]
    exact mul_pos g.2.2.2.1 (div_pos g.2.1 hh)
  rw [← cv_inner, ← cv_inner, ← cv_len, ← cv_len]
  exact snell_transfer_of_update (Real.sqrt_pos.mpr g.2.2.1) hzD (cv_denominator (x := x) g)
    (cv_propT a x t T) (cv_propP a x t P T) hZ hzh hN (by rw [cv_len]; exact hq)
    hZ' hz hz1 (by rw [cv_len]; exact hQ) hlo hhi hG g.2.2.2.2.1 hc hη

private theorem cv_incD {a : Glass} {x : BeamState} {t : ℝ} (g : Guarded a x.q t) :
    a.D x.q t = a.inc x.q t / a.h x.q := by
  have hh : 0 < a.h x.q := Real.sqrt_pos.mpr (sub_pos.mpr g.1)
  rw [Glass.D, Glass.inc, raySlope, ← cv_inner, cv_smul,
      real_inner_smul_right, cv_inner, sub_div, div_self hh.ne']
  ring

private theorem cv_exit_arm {a : Glass} {x : BeamState} {t : ℝ} (g : Guarded a x.q t) :
    3 + a.G - a.travel x t = a.G - a.r * ⟪cv (radial t), a.exit x t⟫ := by
  have hh : 0 < a.h x.q := Real.sqrt_pos.mpr (sub_pos.mpr g.1)
  have hd : 0 < 1 - ⟪cv (face a.r t), a.W x⟫ := by
    have d := cv_incD (x := x) g
    rw [Glass.D, raySlope, ← cv_inner, cv_smul] at d
    rw [Glass.W, d]
    exact div_pos g.2.1 hh
  have eq := (eq_div_iff hd.ne').mp (glass_travel_eq (x := x) g)
  rw [cv_face, real_inner_smul_left, real_inner_smul_left] at eq
  rw [Glass.exit, inner_add_right, real_inner_smul_right]
  linarith only [eq]

def Glass.corr (a : Glass) (q : XY) (t : ℝ) :=
  let S := √(a.disc q t)
  let qt := dp (faceTangent t) q
  (1 + a.r ^ 2) * a.z q t * qt * S / (a.inc q t * (S ^ 2 + (1 + a.r ^ 2) * qt ^ 2))

/-- The concrete scaled angular source has the pairing of Nonvanishing (3). -/
theorem cv_source_formula {a : Glass} {x : BeamState} {t : ℝ} (g : Guarded a x.q t) :
    let T := cv (a.startT x.q t)
    let J := ⟪snellSlope (cv (a.out x.q t)) (a.z x.q t) T, T⟫
    ⟪cv (faceTangent t), T⟫ = 1 ∧ 0 < J ∧
    ⟪cv (a.startP x t), T⟫ = J * (a.G - a.r * ⟪cv (radial t), a.exit x t⟫ -
      a.corr x.q t * ⟪cv (faceTangent t), a.exit x t⟫) := by
  intro T J
  have hh : 0 < a.h x.q := Real.sqrt_pos.mpr (sub_pos.mpr g.1)
  have hs := Real.sqrt_pos.mpr g.2.2.1
  have hz := g.2.2.2.1
  obtain ⟨he, ht, het⟩ := cv_frame t
  have hn : √(a.disc x.q t) + a.r * ⟪cv (a.out x.q t), cv (radial t)⟫ = a.z x.q t := by
    rw [← g.2.2.2.2.2.2, ← cv_inner, cv_face, real_inner_smul_left, real_inner_comm]
    ring
  have hqt : ⟪cv (a.out x.q t), cv (faceTangent t)⟫ = dp (faceTangent t) x.q := by
    rw [cv_out, inner_add_left, real_inner_smul_left, het, mul_zero, add_zero,
      real_inner_comm, cv_inner]
  have hT : T = cv (faceTangent t) +
      (a.r * dp (faceTangent t) x.q / √(a.disc x.q t)) • cv (radial t) := by
    unfold T
    rw [Glass.startT, cv_add, cv_smul]
  have hB : cv (a.faceB x.q t) = (1 / a.h x.q) •
      (cv (a.out x.q t) + (a.r * a.z x.q t) • cv (radial t)) := by
    rw [cv_B, cv_out, Glass.z, Glass.W, add_assoc, ← add_smul]
    rw [show a.r * a.k x.q t + a.r * (a.h x.q - a.k x.q t) = a.h x.q * a.r by ring]
    rw [smul_add, smul_smul, one_div, inv_mul_cancel_left₀ hh.ne']
  obtain ⟨htT, _, hb, hj⟩ := snell_source he ht het hs hz hh hn hqt hT hB
  have hP : cv (a.startP x t) =
      (a.G - a.r * ⟪cv (radial t), a.exit x t⟫) •
        snellSlope (cv (a.out x.q t)) (a.z x.q t) T -
      (⟪cv (faceTangent t), a.exit x t⟫ / (a.z x.q t * (a.inc x.q t / a.h x.q))) •
        cv (a.faceB x.q t) := by
    have heq : cv (a.exitPt x t) = a.exit x t := by
      rw [Glass.exitPt, cv_add, cv_smul, raySlope, cv_smul, Glass.exit, Glass.W]
    dsimp only [Glass.startP]
    rw [cv_sub, cv_smul, cv_smul, cv_slopeD, cv_exit_arm g, cv_incD (x := x) g,
      ← heq, cv_inner, cv_inner]
  refine ⟨htT, ?_, snell_origin hs hz hh g.2.1 hP hb rfl hj rfl⟩
  unfold J
  rw [hj]
  positivity

private theorem exit_proj (a : Glass) (x : BeamState) (t : ℝ) :
    ⟪cv (radial t), a.exit x t⟫ ^ 2 + ⟪cv (faceTangent t), a.exit x t⟫ ^ 2 =
    ‖a.exit x t‖ ^ 2 := by
  have basic (v : XY) : ⟪cv (radial t), cv v⟫ ^ 2 + ⟪cv (faceTangent t), cv v⟫ ^ 2 =
      ‖cv v‖ ^ 2 := by
    rw [cv_inner, cv_inner, cv_len, len_sq]
    simp only [dp, radial, faceTangent]
    linear_combination (v.1 ^ 2 + v.2 ^ 2) * Real.sin_sq_add_cos_sq t
  exact basic ((a.exit x t).re, (a.exit x t).im)

private theorem cv_inc_lower {a : Glass} {x : BeamState} {t M : ℝ}
    (ha : a.admissible) (hm : len x.q ≤ M) :
    a.h x.q - 0.325 * M ≤ a.inc x.q t := by
  rw [Glass.inc]
  apply sub_le_sub_left
  have h := dp_bound (face a.r t) x.q
  rw [face_len ha.2.2.1] at h
  exact h.trans (mul_le_mul ha.2.2.2 hm (len_nonneg _) (by norm_num))

private theorem outgoing_upper {a : Glass} {q : XY} {t Z : ℝ} (g : Guarded a q t)
    (T : ℂ) (hZ : 0 < Z) (hz : Z ≤ a.z q t) :
    ⟪snellSlope (cv (a.out q t)) (a.z q t) T, T⟫ ≤ ‖T‖ ^ 2 / Z ^ 3 := by
  have he := g.2.2.2.2.2.1
  have hq : Z ^ 2 + ‖cv (a.out q t)‖ ^ 2 ≤ 1 := by
    rw [cv_len, len_sq]
    linarith only [he, pow_le_pow_left₀ hZ.le hz 2]
  exact (snell_slope_bounds _ T hZ hz (le_refl _) hq).2

theorem cv_source_bounds {a : Glass} {x : BeamState} {t : ℝ}
    (ha : a.admissible) (g : Guarded a x.q t) (hG : 0.5 ≤ a.G) :
    let P := a.startP x t
    let T := a.startT x.q t
    (len x.q ≤ 0.05 → 0.998 ≤ a.h x.q → 0.893 ≤ √(a.disc x.q t) →
      0.971 ≤ a.z x.q t → ‖a.exit x t‖ ≤ 7.7 → -2.3 * len T ^ 2 < dp P T) ∧
    (len x.q ≤ 0.238 → 0.971 ≤ a.h x.q → 0.750 ≤ √(a.disc x.q t) →
      0.895 ≤ a.z x.q t → ‖a.exit x t‖ ≤ 13.8 → -9.3 * len T ^ 2 < dp P T) ∧
    (len x.q ≤ 0.445 → 0.895 ≤ a.h x.q → 0.494 ≤ √(a.disc x.q t) →
      0.720 ≤ a.z x.q t → ‖a.exit x t‖ ≤ 27.7 → 20 ≤ a.G → 0 < dp P T) := by
  intro P T
  obtain ⟨ht, hj, hp⟩ := cv_source_formula (x := x) g
  have hT : cv T ≠ 0 := by
    intro h
    change ⟪cv (faceTangent t), cv T⟫ = 1 at ht
    rw [h, inner_zero_right] at ht
    norm_num at ht
  obtain ⟨h₁, h₂, h₃⟩ := snell_origin_bounds hT hj hG hp
  have hqt : |dp (faceTangent t) x.q| ≤ len x.q := by
    have hn : ‖cv (faceTangent t)‖ = 1 := by
      have h := (cv_frame t).2.1
      rw [real_inner_self_eq_norm_sq] at h
      nlinarith only [h, norm_nonneg (cv (faceTangent t))]
    rw [← cv_inner, ← cv_len]
    simpa [hn] using abs_real_inner_le_norm (cv (faceTangent t)) (cv x.q)
  have hz := g.2.2.2.1
  have hz1 : a.z x.q t ≤ 1 := by
    have he := g.2.2.2.2.2.1
    rw [← len_sq] at he
    nlinarith only [he, sq_nonneg (len (a.out x.q t))]
  obtain ⟨c₁, c₂, c₃⟩ := snell_correction_constants
    (C := a.corr x.q t) (qt := dp (faceTangent t) x.q) (I := a.inc x.q t)
    (pow_le_pow_left₀ ha.2.2.1 ha.2.2.2 2) hz hz1 (Real.sqrt_pos.mpr g.2.2.1) rfl
  rw [← cv_inner, ← cv_len]
  refine ⟨?_, ?_, ?_⟩
  · intro m h s z e
    have inc := cv_inc_lower (x := x) (t := t) ha m
    exact h₁ (c₁ (hqt.trans m) s (by linarith only [inc, h]))
      ((exit_proj a x t).trans_le (pow_le_pow_left₀ (norm_nonneg _) e 2))
      (outgoing_upper g _ (by norm_num) z)
  · intro m h s z e
    have inc := cv_inc_lower (x := x) (t := t) ha m
    exact h₂ (c₂ (hqt.trans m) s (by linarith only [inc, h]))
      ((exit_proj a x t).trans_le (pow_le_pow_left₀ (norm_nonneg _) e 2))
      (outgoing_upper g _ (by norm_num) z)
  · intro m h _ _ e G
    have inc := cv_inc_lower (x := x) (t := t) ha m
    have le : a.z x.q t ≤ a.h x.q := sub_le_self _ g.2.2.2.2.1
    have cmp : a.z x.q t * (1 - 0.325 * (0.445 / 0.895)) ≤ a.inc x.q t := by
      norm_num
      linarith only [inc, h, le]
    exact h₃ (c₃ cmp) ((exit_proj a x t).trans_le (pow_le_pow_left₀ (norm_nonneg _) e 2)) G

end
end PhaseScan

#print axioms PhaseScan.cv_slopeD
#print axioms PhaseScan.cv_frame
#print axioms PhaseScan.cv_denominator
#print axioms PhaseScan.cv_propT
#print axioms PhaseScan.cv_propP
#print axioms PhaseScan.cv_signed_transfer
#print axioms PhaseScan.cv_source_formula
#print axioms PhaseScan.cv_source_bounds
