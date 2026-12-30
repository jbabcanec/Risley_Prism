import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.LinearCombination
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-!
Signed transport of a scaled angular perturbation, following Nonvanishing.md.

The inputs are the differentiated Snell updates, the launch radius and the
angular enclosures in the note. The lemmas work in real inner product space,
with signed axial lengths and angular derivatives in radians. In particular
snell_position_table proves the signed travel bounds from the position
updates. snell_transfer_of_update and snell_origin_bounds supply hypotheses
for snell_positive_pairing. snell_interpolate checks the straight homotopy
pointwise. The derivative formulas, the substitution from the two-coordinate
ray tracer into these hypotheses and the topological degree argument remain
written mathematics.
-/

namespace PhaseScan
open scoped RealInnerProductSpace
variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- The two slope responses can be arbitrary vectors here. The transpose
inverse correction at a tilted face cancels the momentum update exactly. -/
theorem snell_transport {P T P' T' Rg Ra e B : E} {b S zD L G : ℝ}
    (hS : 0 < S) (hzD : 0 < zD) (hden : S + b * ⟪B, e⟫ = zD)
    (hT : T' = T + (b / S * ⟪B, T⟫) • e)
    (hP : P' = (P + L • Rg - (b / zD * ⟪e, P + L • Rg⟫) • B)
      + (3 + G - L) • Ra) :
    ⟪P', T'⟫ - ⟪P, T⟫ = L * ⟪Rg, T⟫ + (3 + G - L) * ⟪Ra, T'⟫ := by
  have cancel (X : E) : ⟪X - (b / zD * ⟪e, X⟫) • B, T'⟫ = ⟪X, T⟫ := by
    rw [hT, inner_sub_left, real_inner_smul_left, inner_add_right,
      inner_add_right, real_inner_smul_right, real_inner_smul_right,
      real_inner_comm X e]
    field_simp
    rw [← hden]
    ring
  rw [hP, inner_add_left, cancel, inner_add_left, real_inner_smul_left,
    real_inner_smul_left]
  ring

/-- A completion of squares replaces the symmetric eigenvalue calculation.
The bound also works for a passive slot with r = 0 or k = 0. -/
theorem snell_momentum {T T' W e : E} {r k S : ℝ}
    (hS : 0 < S) (hk : 0 ≤ k)
    (hT : T' = T + (r * k / S * ⟪W + r • e, T⟫) • e) :
    (1 - k * ‖W‖ ^ 2 / (4 * S)) * ‖T‖ ^ 2 ≤ ⟪T', T⟫ := by
  have hc : ⟪W, T⟫ ^ 2 ≤ ‖W‖ ^ 2 * ‖T‖ ^ 2 := by
    rw [← mul_pow, sq_le_sq, abs_of_nonneg (mul_nonneg (norm_nonneg W) (norm_nonneg T))]
    exact abs_real_inner_le_norm _ _
  have bound : 0 ≤ ‖W‖ ^ 2 * ‖T‖ ^ 2 +
      4 * r * (⟪W, T⟫ + r * ⟪e, T⟫) * ⟪e, T⟫ := by
    nlinarith only [hc, sq_nonneg (⟪W, T⟫ + 2 * r * ⟪e, T⟫)]
  rw [hT, inner_add_left, real_inner_self_eq_norm_sq, real_inner_smul_left,
      inner_add_left, real_inner_smul_left]
  field_simp
  linarith only [mul_nonneg hk bound]

/-- Positive momentum pairing gives a nonzero propagated direction and
the squared gain used to transport lower estimates through signed travel. -/
theorem snell_gain {T T' : E} {c η : ℝ} (hT : T ≠ 0)
    (hc : 0 < c) (hη : η ≤ c ^ 2) (h : c * ‖T‖ ^ 2 ≤ ⟪T', T⟫) :
    0 < ⟪T', T⟫ ∧ η * ‖T‖ ^ 2 ≤ ‖T'‖ ^ 2 := by
  have hn : 0 < ‖T‖ := norm_pos_iff.mpr hT
  refine ⟨lt_of_lt_of_le (by positivity) h, ?_⟩
  have hmul : c * ‖T‖ ≤ ‖T'‖ := by
    apply le_of_mul_le_mul_right _ hn
    rw [mul_assoc, ← sq]
    exact (h.trans (le_abs_self _)).trans (abs_real_inner_le_norm _ _)
  exact (mul_le_mul_of_nonneg_right hη (sq_nonneg _)).trans
    (by rw [← mul_pow]; exact pow_le_pow_left₀ (by positivity) hmul 2)

/-- Derivative of transverse slope in a medium of axial momentum h. -/
noncomputable def snellSlope (q : E) (h : ℝ) (T : E) : E :=
  (1 / h) • T + (⟪q, T⟫ / h ^ 3) • q

theorem snell_slope_pairing (q T : E) (h : ℝ) :
    ⟪snellSlope q h T, T⟫ = ‖T‖ ^ 2 / h + ⟪q, T⟫ ^ 2 / h ^ 3 := by
  simp only [snellSlope, inner_add_left, real_inner_smul_left, real_inner_self_eq_norm_sq]
  ring

/-- Rayleigh bounds for the slope derivative in glass or air.
The multiplier on the right is n²/h³ for index n. -/
theorem snell_slope_range (q T : E) {h : ℝ} (hh : 0 < h) :
    ‖T‖ ^ 2 / h ≤ ⟪snellSlope q h T, T⟫ ∧
    ⟪snellSlope q h T, T⟫ ≤ (h ^ 2 + ‖q‖ ^ 2) / h ^ 3 * ‖T‖ ^ 2 := by
  rw [snell_slope_pairing]
  have hc : ⟪q, T⟫ ^ 2 ≤ ‖q‖ ^ 2 * ‖T‖ ^ 2 := by
    rw [← mul_pow, sq_le_sq, abs_of_nonneg (mul_nonneg (norm_nonneg q) (norm_nonneg T))]
    exact abs_real_inner_le_norm _ _
  constructor
  · exact le_add_of_nonneg_right (by positivity)
  · field_simp
    linarith only [hc]

/-- Source identities at the originating face. The input qt is the same
tangent component before and after the kick. The equivalent formula for B
uses Q + (r z) e = q + (r h) e. -/
theorem snell_source {e t T Q B : E} {r qt S z h : ℝ}
    (he : ⟪e, e⟫ = 1) (ht : ⟪t, t⟫ = 1) (het : ⟪e, t⟫ = 0)
    (hS : 0 < S) (hz : 0 < z) (hh : 0 < h)
    (hn : S + r * ⟪Q, e⟫ = z) (hqt : ⟪Q, t⟫ = qt)
    (hT : T = t + (r * qt / S) • e) (hB : B = (1 / h) • (Q + (r * z) • e)) :
    ⟪t, T⟫ = 1 ∧ ⟪Q, T⟫ = z * qt / S ∧
    ⟪B, T⟫ = (1 + r ^ 2) * z * qt / (h * S) ∧
    ⟪snellSlope Q z T, T⟫ = (1 + (1 + r ^ 2) * qt ^ 2 / S ^ 2) / z := by
  have ht' : ⟪t, T⟫ = 1 := by
    rw [hT, inner_add_right, ht, real_inner_smul_right, real_inner_comm e t, het]
    ring
  have he' : ⟪e, T⟫ = r * qt / S := by
    rw [hT, inner_add_right, het, real_inner_smul_right, he]
    ring
  have hQ : ⟪Q, T⟫ = z * qt / S := by
    rw [hT, inner_add_right, hqt, real_inner_smul_right, ← hn]
    field_simp
  refine ⟨ht', hQ, ?_, ?_⟩
  · rw [hB, real_inner_smul_left, inner_add_left, hQ, real_inner_smul_left, he']
    field_simp
  · have hnorm : ‖T‖ ^ 2 = 1 + (r * qt / S) ^ 2 := by
      rw [← real_inner_self_eq_norm_sq]
      calc
        _ = ⟪t + (r * qt / S) • e, T⟫ := congrArg (fun x => ⟪x, T⟫) hT
        _ = _ := by rw [inner_add_left, ht', real_inner_smul_left, he', sq]
    rw [snell_slope_pairing, hnorm, hQ]
    field_simp
    ring

/-- Exact factorization of the originating position-momentum pairing.
Here I = hD, Et and Ee are the components of the exit point. -/
theorem snell_origin {P T R B : E} {r qt S z h I G Et Ee J C : ℝ}
    (hS : 0 < S) (hz : 0 < z) (hh : 0 < h) (hI : 0 < I)
    (hP : P = (G - r * Ee) • R - (Et / (z * (I / h))) • B)
    (hB : ⟪B, T⟫ = (1 + r ^ 2) * z * qt / (h * S))
    (hR : ⟪R, T⟫ = J) (hJ : J = (1 + (1 + r ^ 2) * qt ^ 2 / S ^ 2) / z)
    (hC : C = (1 + r ^ 2) * z * qt * S / (I * (S ^ 2 + (1 + r ^ 2) * qt ^ 2))) :
    ⟪P, T⟫ = J * (G - r * Ee - C * Et) := by
  have hd : 0 < S ^ 2 + (1 + r ^ 2) * qt ^ 2 := by positivity
  have correction : J * C = (1 + r ^ 2) * qt / (I * S) := by
    rw [hJ, hC]
    field_simp
  rw [hP, inner_sub_left, real_inner_smul_left, real_inner_smul_left, hR, hB,
      mul_sub J (G - r * Ee), ← mul_assoc J C Et, correction]
  field_simp

private theorem arm_upper {r C Ee Et γ R : ℝ} (hγ : 0 ≤ γ) (hR : 0 ≤ R)
    (hc : r ^ 2 + C ^ 2 ≤ γ ^ 2) (hp : Ee ^ 2 + Et ^ 2 ≤ R ^ 2) :
    r * Ee + C * Et ≤ γ * R := by
  have h : (r * Ee + C * Et) ^ 2 ≤ (γ * R) ^ 2 := by
    rw [mul_pow]
    have he := mul_le_mul hc hp (by positivity) (sq_nonneg _)
    nlinarith only [he, sq_nonneg (r * Et - C * Ee)]
  exact (le_abs_self _).trans ((sq_le_sq.mp h).trans_eq (abs_of_nonneg (by positivity)))

private theorem signed_arm {r C Ee Et γ R J G X Z c : ℝ}
    (hγ : 0 ≤ γ) (hR : 0 ≤ R)
    (hc : r ^ 2 + C ^ 2 ≤ γ ^ 2) (hp : Ee ^ 2 + Et ^ 2 ≤ R ^ 2)
    (hG : 1 / 2 ≤ G) (hJ : 0 < J) (hj : J ≤ X / Z ^ 3) (hx : 0 < X)
    (hn : 1 / 2 - γ * R ≤ 0) (hbudget : c < (1 / 2 - γ * R) / Z ^ 3) :
    c * X < J * (G - r * Ee - C * Et) := by
  have harm : 1 / 2 - γ * R ≤ G - r * Ee - C * Et := by
    linarith only [hG, arm_upper hγ hR hc hp]
  calc
    _ < (1 / 2 - γ * R) / Z ^ 3 * X := mul_lt_mul_of_pos_right hbudget hx
    _ = X / Z ^ 3 * (1 / 2 - γ * R) := by ring
    _ ≤ J * (1 / 2 - γ * R) := mul_le_mul_of_nonpos_right hj hn
    _ ≤ _ := mul_le_mul_of_nonneg_left harm hJ.le

/-- The three independent implications use the angle and position bounds
at the respective source slots. J is the air slope pairing. -/
theorem snell_origin_bounds {P T : E} {r C Ee Et J G : ℝ}
    (hT : T ≠ 0) (hJ : 0 < J) (hG : 0.5 ≤ G)
    (hp : ⟪P, T⟫ = J * (G - r * Ee - C * Et)) :
    (r ^ 2 + C ^ 2 ≤ 0.332 ^ 2 → Ee ^ 2 + Et ^ 2 ≤ 7.7 ^ 2 →
      J ≤ ‖T‖ ^ 2 / 0.971 ^ 3 → -2.3 * ‖T‖ ^ 2 < ⟪P, T⟫) ∧
    (r ^ 2 + C ^ 2 ≤ 0.511 ^ 2 → Ee ^ 2 + Et ^ 2 ≤ 13.8 ^ 2 →
      J ≤ ‖T‖ ^ 2 / 0.895 ^ 3 → -9.3 * ‖T‖ ^ 2 < ⟪P, T⟫) ∧
    (r ^ 2 + C ^ 2 ≤ 0.707 ^ 2 → Ee ^ 2 + Et ^ 2 ≤ 27.7 ^ 2 →
      20 ≤ G → 0 < ⟪P, T⟫) := by
  rw [hp]
  have hx : 0 < ‖T‖ ^ 2 := sq_pos_of_pos (norm_pos_iff.mpr hT)
  have hg : 1 / 2 ≤ G := by linarith only [hG]
  refine ⟨?_, ?_, ?_⟩
  · intro hc he hj
    exact signed_arm (by norm_num) (by norm_num) hc he hg hJ hj hx
      (by norm_num) (by norm_num)
  · intro hc he hj
    exact signed_arm (by norm_num) (by norm_num) hc he hg hJ hj hx
      (by norm_num) (by norm_num)
  · intro hc he h20
    have ha := arm_upper (by norm_num) (by norm_num) hc he
    exact mul_pos hJ (by linarith only [ha, h20])

/-- Signed update with the enclosures of Nonvanishing.md. X, Y are the
incoming and outgoing squared momentum norms. Rg and Ra are the two
Rayleigh pairings. The equation is the conclusion of snell_transport. -/
def SnellTransfer (p p' X Y Z Z' η lo hi Gmin : ℝ) : Prop :=
  ∃ L G Rg Ra : ℝ, lo ≤ L ∧ L ≤ hi ∧ Gmin ≤ G ∧
    X / 1.55 ≤ Rg ∧ Rg ≤ X / Z ^ 3 ∧ Y ≤ Ra ∧ Ra ≤ Y / Z' ^ 3 ∧
    η * X ≤ Y ∧ p' - p = L * Rg + (3 + G - L) * Ra

/-- The last air leg is positive but the preceding glass leg can be negative. -/
theorem snell_last_transfer {p p' X Y : ℝ} (hx : 0 ≤ X)
    (h : SnellTransfer p p' X Y 0.895 0.720 0.817 (-4.84) 12 20) :
    15.9 * X ≤ p' - p := by
  obtain ⟨L, G, Rg, Ra, hlo, hhi, hg, hgl, hgu, hal, _, hgain, hstep⟩ := h
  have hax : 0.817 * X ≤ Ra := hgain.trans hal
  have hair : (23 - L) * (0.817 * X) ≤ (3 + G - L) * Ra := by
    exact mul_le_mul (by linarith only [hg]) hax (by positivity) (by linarith only [hg, hhi])
  rw [hstep]
  rw [le_div_iff₀ (by norm_num)] at hgu
  rw [div_le_iff₀ (by norm_num)] at hgl
  rcases le_total L 0 with hn | hn
  · have hglass := mul_le_mul_of_nonpos_left hgu hn
    linarith only [hglass, hair, hx, mul_le_mul_of_nonneg_right hlo hx]
  · have hglass := mul_le_mul_of_nonneg_left hgl hn
    linarith only [hglass, hair, hx, mul_le_mul_of_nonneg_right hhi hx]

/-- Grouping the last two slots handles a possibly negative middle air
length. The gain bound is applied only after these terms are combined. -/
theorem snell_two_transfers {p p' p'' X Y Z : ℝ} (hx : 0 ≤ X)
    (h2 : SnellTransfer p p' X Y 0.971 0.895 0.974 (-0.95) 7.47 0.5)
    (h3 : SnellTransfer p' p'' Y Z 0.895 0.720 0.817 (-4.84) 12 20) :
    9 * X ≤ p'' - p := by
  obtain ⟨L, G, Rg, Ra, hlo, hhi, hg, hgl, hgu, hal, hau, hgain, hstep⟩ := h2
  have hy : 0 ≤ Y := le_trans (by positivity) hgain
  have hlast := snell_last_transfer hy h3
  have hglass := mul_le_mul_of_nonneg_right hlo (le_trans (by positivity) hgl)
  have hair : (3.5 - 7.47) * Ra ≤ (3 + G - L) * Ra :=
    mul_le_mul_of_nonneg_right (by linarith only [hg, hhi]) (hy.trans hal)
  rw [le_div_iff₀ (by norm_num)] at hgu
  rw [le_div_iff₀ (by norm_num)] at hau
  linarith only [hglass, hair, hstep, hlast, hx, hgain, hau, hgu]

/-- A scaled screen column is nonzero when its pairing is positive. -/
theorem snell_column_nonzero {P T : E} (h : 0 < ⟪P, T⟫) : P ≠ 0 ∧ T ≠ 0 := by
  constructor
  · rintro rfl
    simp at h
  · rintro rfl
    simp at h

/-- The source bound at slot one or two survives every later signed
transfer. The third slot needs only the local source bound. -/
theorem snell_positive_pairing {P₁ P₂ P₃ T₁ T₂ T₃ : E}
    (h : (-2.3 * ‖T₁‖ ^ 2 < ⟪P₁, T₁⟫ ∧
        SnellTransfer ⟪P₁, T₁⟫ ⟪P₂, T₂⟫ (‖T₁‖ ^ 2) (‖T₂‖ ^ 2)
          0.971 0.895 0.974 (-0.95) 7.47 0.5 ∧
        SnellTransfer ⟪P₂, T₂⟫ ⟪P₃, T₃⟫ (‖T₂‖ ^ 2) (‖T₃‖ ^ 2)
          0.895 0.720 0.817 (-4.84) 12 20) ∨
      (-9.3 * ‖T₂‖ ^ 2 < ⟪P₂, T₂⟫ ∧
        SnellTransfer ⟪P₂, T₂⟫ ⟪P₃, T₃⟫ (‖T₂‖ ^ 2) (‖T₃‖ ^ 2)
          0.895 0.720 0.817 (-4.84) 12 20) ∨
      0 < ⟪P₃, T₃⟫) :
    0 < ⟪P₃, T₃⟫ ∧ P₃ ≠ 0 ∧ T₃ ≠ 0 := by
  suffices h' : 0 < ⟪P₃, T₃⟫ from ⟨h', snell_column_nonzero h'⟩
  rcases h with ⟨h1, h2, h3⟩ | ⟨h2, h3⟩ | h3
  · linarith only [h1, snell_two_transfers (sq_nonneg _) h2 h3, sq_nonneg ‖T₁‖]
  · linarith only [h2, snell_last_transfer (sq_nonneg _) h3, sq_nonneg ‖T₂‖]
  · exact h3

/-- If the incoming air axial momentum is at least Z, the same bound
Z⁻³ controls the slope response even in glass. N is an index ceiling. -/
theorem snell_slope_bounds (q T : E) {h Z N : ℝ}
    (hz : 0 < Z) (hzh : Z ≤ h) (hN : h ≤ N) (hq : Z ^ 2 + ‖q‖ ^ 2 ≤ 1) :
    ‖T‖ ^ 2 / N ≤ ⟪snellSlope q h T, T⟫ ∧
    ⟪snellSlope q h T, T⟫ ≤ ‖T‖ ^ 2 / Z ^ 3 := by
  have hh := hz.trans_le hzh
  obtain ⟨hlo, hhi⟩ := snell_slope_range q T hh
  refine ⟨le_trans (div_le_div_of_nonneg_left (sq_nonneg _) hh hN) hlo, hhi.trans ?_⟩
  have h1 : 0 ≤ 1 - Z ^ 2 := by linarith only [hq, sq_nonneg ‖q‖]
  have h2 := pow_le_pow_left₀ hz.le hzh 2
  have h3 : Z ^ 2 * (h ^ 2 + ‖q‖ ^ 2) ≤ h ^ 2 := by
    linarith only [mul_le_mul_of_nonneg_left hq (sq_nonneg Z),
      mul_le_mul_of_nonneg_left h2 h1]
  have h4 : Z ^ 3 * (h ^ 2 + ‖q‖ ^ 2) ≤ h ^ 3 := by
    linarith only [mul_le_mul_of_nonneg_left h3 hz.le,
      mul_le_mul_of_nonneg_right hzh (sq_nonneg h)]
  field_simp
  linarith only [mul_le_mul_of_nonneg_right h4 (sq_nonneg ‖T‖)]

/-- Construct a scalar transfer from the vector formulas for the two
derivatives. The gain hypothesis uses the coefficient of snell_momentum. -/
theorem snell_transfer_of_update {P T P' T' e q Q W : E}
    {r k h z S zD L G Z Z' η lo hi Gmin : ℝ}
    (hS : 0 < S) (hzD : 0 < zD)
    (hden : S + r * k * ⟪W + r • e, e⟫ = zD)
    (hT : T' = T + (r * k / S * ⟪W + r • e, T⟫) • e)
    (hP : P' = (P + L • snellSlope q h T -
        (r * k / zD * ⟪e, P + L • snellSlope q h T⟫) • (W + r • e))
      + (3 + G - L) • snellSlope Q z T')
    (hZ : 0 < Z) (hzh : Z ≤ h) (hN : h ≤ 1.55) (hq : Z ^ 2 + ‖q‖ ^ 2 ≤ 1)
    (hZ' : 0 < Z') (hz : Z' ≤ z) (hz1 : z ≤ 1) (hQ : Z' ^ 2 + ‖Q‖ ^ 2 ≤ 1)
    (hlo : lo ≤ L) (hhi : L ≤ hi) (hG : Gmin ≤ G)
    (hk : 0 ≤ k) (hc : 0 < 1 - k * ‖W‖ ^ 2 / (4 * S))
    (hη : η ≤ (1 - k * ‖W‖ ^ 2 / (4 * S)) ^ 2) :
    SnellTransfer ⟪P, T⟫ ⟪P', T'⟫ (‖T‖ ^ 2) (‖T'‖ ^ 2) Z Z' η lo hi Gmin := by
  obtain ⟨hgl, hgu⟩ := snell_slope_bounds q T hZ hzh hN hq
  obtain ⟨hal, hau⟩ := snell_slope_bounds Q T' hZ' hz hz1 hQ
  refine ⟨L, G, _, _, hlo, hhi, hG, hgl, hgu, by simpa using hal, hau, ?_,
    snell_transport hS hzD hden hT hP⟩
  by_cases ht : T = 0
  · simp [ht]
  · exact (snell_gain ht hc hη (snell_momentum hS hk hT)).2

private theorem momentum_constants {k K S s w W η : ℝ}
    (hk : 0 ≤ k) (hK : k ≤ K) (hs : 0 < s) (hS : s ≤ S) (hw : 0 ≤ W) (hW : W ≤ w)
    (hc : 0 < 1 - K * w ^ 2 / (4 * s)) (he : η ≤ (1 - K * w ^ 2 / (4 * s)) ^ 2) :
    0 < 1 - k * W ^ 2 / (4 * S) ∧ η ≤ (1 - k * W ^ 2 / (4 * S)) ^ 2 := by
  have hkW := mul_le_mul hK (pow_le_pow_left₀ hw hW 2) (sq_nonneg W) (hk.trans hK)
  have hpos : 0 < S := hs.trans_le hS
  have hk' : 0 ≤ K := hk.trans hK
  have hrat : k * W ^ 2 / (4 * S) ≤ K * w ^ 2 / (4 * s) := by
    exact (div_le_div_of_nonneg_right hkW (by positivity)).trans
      (div_le_div_of_nonneg_left (by positivity) (by positivity) (by linarith only [hS]))
  have h := sub_le_sub_left hrat 1
  exact ⟨hc.trans_le h, he.trans (pow_le_pow_left₀ hc.le h 2)⟩

omit [InnerProductSpace ℝ E] in
/-- Squared gain at slot two and slot three from the prior enclosures. -/
theorem snell_gain_constants {k S : ℝ} (W : E) (hk : 0 ≤ k) :
    (k ≤ 0.55 * 1.157 → 0.750 ≤ S → ‖W‖ ≤ 0.238 / 0.971 →
      0 < 1 - k * ‖W‖ ^ 2 / (4 * S) ∧ 0.974 ≤ (1 - k * ‖W‖ ^ 2 / (4 * S)) ^ 2) ∧
    (k ≤ 0.55 * 1.390 → 0.494 ≤ S → ‖W‖ ≤ 0.445 / 0.895 →
      0 < 1 - k * ‖W‖ ^ 2 / (4 * S) ∧ 0.817 ≤ (1 - k * ‖W‖ ^ 2 / (4 * S)) ^ 2) := by
  constructor <;> intro hK hS hW <;>
    exact momentum_constants hk hK (by norm_num) hS (norm_nonneg _) hW
      (by norm_num) (by norm_num)

/-- The first local correction estimate, useful for slots one and two. -/
theorem snell_correction_small {r qt S I z C M s i : ℝ}
    (hr : r ^ 2 ≤ 0.325 ^ 2) (hz : 0 < z) (hz1 : z ≤ 1)
    (hqt : |qt| ≤ M) (hs : 0 < s) (hS : s ≤ S) (hi : 0 < i) (hI : i ≤ I)
    (hc : C = (1 + r ^ 2) * z * qt * S / (I * (S ^ 2 + (1 + r ^ 2) * qt ^ 2))) :
    |C| ≤ (1 + 0.325 ^ 2) * M / (i * s) := by
  have hsp := hs.trans_le hS
  have hip := hi.trans_le hI
  have hd : 0 < I * (S ^ 2 + (1 + r ^ 2) * qt ^ 2) := by positivity
  have hnum : (1 + r ^ 2) * z ≤ 1 + 0.325 ^ 2 := by
    exact (mul_le_of_le_one_right (by positivity) hz1).trans (by linarith only [hr])
  have hn := mul_le_mul hnum hqt (abs_nonneg _) (by positivity)
  have hden : (i * s) * S ≤ I * (S ^ 2 + (1 + r ^ 2) * qt ^ 2) := by
    rw [mul_assoc]
    apply mul_le_mul hI _ (by positivity) hip.le
    exact (show s * S ≤ S ^ 2 by rw [sq]; exact mul_le_mul_of_nonneg_right hS hsp.le).trans
      (le_add_of_nonneg_right (by positivity))
  rw [hc, abs_div, abs_of_pos hd, abs_mul, abs_mul, abs_of_pos hsp,
      abs_of_pos (show 0 < (1 + r ^ 2) * z by positivity)]
  calc
    _ ≤ (1 + 0.325 ^ 2) * M * S / ((i * s) * S) :=
      (div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_right hn hsp.le) hd.le).trans
        (div_le_div_of_nonneg_left (by have := (abs_nonneg qt).trans hqt; positivity)
          (by positivity) hden)
    _ = _ := by field_simp

/-- The stronger correction bound for the last slot. Use d = 1 - U w.
The hypothesis z d ≤ I follows from z ≤ h and d ≤ D. -/
theorem snell_correction_large {r qt S I z C d : ℝ}
    (hr : r ^ 2 ≤ 0.325 ^ 2) (hz : 0 < z) (hd : 0 < d)
    (hS : 0 < S) (hI : z * d ≤ I)
    (hc : C = (1 + r ^ 2) * z * qt * S / (I * (S ^ 2 + (1 + r ^ 2) * qt ^ 2))) :
    C ^ 2 ≤ (1 + 0.325 ^ 2) / (4 * d ^ 2) := by
  let A := 1 + r ^ 2
  have hA : 0 < A := by unfold A; positivity
  have hip : 0 < I := lt_of_lt_of_le (by positivity) hI
  have ham : 4 * A * qt ^ 2 * S ^ 2 ≤ (S ^ 2 + A * qt ^ 2) ^ 2 := by
    nlinarith only [sq_nonneg (S ^ 2 - A * qt ^ 2)]
  have hzd := pow_le_pow_left₀ (show 0 ≤ z * d by positivity) hI 2
  have hprod := mul_le_mul hzd ham (by positivity) (sq_nonneg _)
  calc
    _ ≤ A / (4 * d ^ 2) := by
      rw [hc, div_pow]
      change (A * z * qt * S) ^ 2 / (I * (S ^ 2 + A * qt ^ 2)) ^ 2 ≤ _
      rw [div_le_div_iff₀ (by positivity) (by positivity)]
      linarith only [mul_le_mul_of_nonneg_left hprod hA.le]
    _ ≤ _ := div_le_div_of_nonneg_right (by unfold A; linarith only [hr]) (by positivity)

/-- Numerical local correction thresholds from the three sets of
enclosures for incidence, normal and incident transverse momentum. -/
theorem snell_correction_constants {r qt S I z C : ℝ}
    (hr : r ^ 2 ≤ 0.325 ^ 2) (hz : 0 < z) (hz1 : z ≤ 1) (hS : 0 < S)
    (hc : C = (1 + r ^ 2) * z * qt * S / (I * (S ^ 2 + (1 + r ^ 2) * qt ^ 2))) :
    (|qt| ≤ 0.05 → 0.893 ≤ S → 0.998 - 0.325 * 0.05 ≤ I →
      r ^ 2 + C ^ 2 ≤ 0.332 ^ 2) ∧
    (|qt| ≤ 0.238 → 0.750 ≤ S → 0.971 - 0.325 * 0.238 ≤ I →
      r ^ 2 + C ^ 2 ≤ 0.511 ^ 2) ∧
    (z * (1 - 0.325 * (0.445 / 0.895)) ≤ I → r ^ 2 + C ^ 2 ≤ 0.707 ^ 2) := by
  refine ⟨?_, ?_, ?_⟩
  · intro hq hs hi
    have h := snell_correction_small hr hz hz1 hq (by norm_num) hs (by norm_num) hi hc
    have h2 := pow_le_pow_left₀ (abs_nonneg _) h 2
    rw [sq_abs] at h2
    exact (add_le_add hr h2).trans (by norm_num)
  · intro hq hs hi
    have h := snell_correction_small hr hz hz1 hq (by norm_num) hs (by norm_num) hi hc
    have h2 := pow_le_pow_left₀ (abs_nonneg _) h 2
    rw [sq_abs] at h2
    exact (add_le_add hr h2).trans (by norm_num)
  · intro hi
    have h := snell_correction_large hr hz (by norm_num) hS hi hc
    exact (add_le_add hr h).trans (by norm_num)

/-- Pointwise nonvanishing of each straight homotopy used in the
direction argument. Continuity of the input vector fields is separate. -/
theorem snell_interpolate {P T : E} (h : 0 < ⟪P, T⟫) {u : ℝ} (hu : 0 ≤ u) (hu1 : u ≤ 1) :
    (1 - u) • P + u • T ≠ 0 := by
  have ht := sq_pos_of_pos (norm_pos_iff.mpr (snell_column_nonzero h).2)
  suffices h' : 0 < ⟪(1 - u) • P + u • T, T⟫ from (snell_column_nonzero h').1
  rw [inner_add_left, real_inner_smul_left, real_inner_smul_left, real_inner_self_eq_norm_sq]
  rcases hu1.eq_or_lt with rfl | hlt
  · simpa using ht
  · exact add_pos_of_pos_of_nonneg (mul_pos (by linarith only [hlt]) h)
      (mul_nonneg hu ht.le)

/-- Signed glass length and exit radius from the local prior. -/
theorem snell_glass_bound {p u W : E} {L P w lo hi R : ℝ}
    (hL : L = (3 + ⟪u, p⟫) / (1 - ⟪u, W⟫)) (hu : ‖u‖ ≤ 0.325)
    (hp : ‖p‖ ≤ P) (hw : ‖W‖ ≤ w) (hd : 0 < 1 - 0.325 * w)
    (hlo : lo ≤ 0) (hb : -lo ≤ hi)
    (hm : lo * (1 - 0.325 * w) ≤ 3 - 0.325 * P)
    (hM : 3 + 0.325 * P ≤ hi * (1 - 0.325 * w)) (hR : P + hi * w ≤ R) :
    lo ≤ L ∧ L ≤ hi ∧ ‖p + L • W‖ ≤ R := by
  have hq := (abs_real_inner_le_norm u p).trans
    (mul_le_mul hu hp (norm_nonneg _) (by norm_num))
  have hd' : 1 - 0.325 * w ≤ 1 - ⟪u, W⟫ := by
    apply sub_le_sub_left
    exact ((le_abs_self _).trans (abs_real_inner_le_norm _ _)).trans
      (mul_le_mul hu hw (norm_nonneg _) (by norm_num))
  have hdpos := hd.trans_le hd'
  have hhi : 0 ≤ hi := by linarith only [hlo, hb]
  have h1 : lo ≤ L := by
    rw [hL, le_div_iff₀ hdpos]
    linarith only [(abs_le.mp hq).1, hm, mul_le_mul_of_nonpos_left hd' hlo]
  have h2 : L ≤ hi := by
    rw [hL, div_le_iff₀ hdpos]
    linarith only [(abs_le.mp hq).2, hM, mul_le_mul_of_nonneg_left hd' hhi]
  have habs : |L| ≤ hi := abs_le.mpr ⟨by linarith only [h1, hb], h2⟩
  refine ⟨h1, h2, (norm_add_le _ _).trans ?_⟩
  rw [norm_smul, Real.norm_eq_abs]
  exact (add_le_add hp (mul_le_mul habs hw (norm_nonneg _) hhi)).trans hR

/-- The entry radius after a signed air gap. For negative air travel
one can use high glass length minus 3.5 as the absolute air bound. -/
theorem snell_gap_bound {p W V : E} {L G P w v lo hi R P' : ℝ}
    (hp : ‖p‖ ≤ P) (hw : ‖W‖ ≤ w) (hv : ‖V‖ ≤ v) (hwv : w ≤ v)
    (hg : 0.5 ≤ G) (hG : G ≤ 15) (hl : lo ≤ L) (hh : L ≤ hi)
    (hlo : lo ≤ 0) (he : ‖p + L • W‖ ≤ R)
    (hpos : P + 18 * v - lo * (w + v) ≤ P')
    (hneg : R + (hi - 3.5) * v ≤ P') :
    ‖p + L • W + (3 + G - L) • V‖ ≤ P' := by
  have hw0 := (norm_nonneg W).trans hw
  have hv0 := (norm_nonneg V).trans hv
  refine (norm_add_le _ _).trans ?_
  rw [norm_smul, Real.norm_eq_abs]
  have hair := mul_le_mul_of_nonneg_left hv (abs_nonneg (3 + G - L))
  rcases le_total 0 (3 + G - L) with ha | ha
  · rw [abs_of_nonneg ha] at hair ⊢
    have hglass := norm_add_le p (L • W)
    rw [norm_smul, Real.norm_eq_abs] at hglass
    have hgw := mul_le_mul_of_nonneg_left hw (abs_nonneg L)
    have h18 := mul_le_mul_of_nonneg_right hG hv0
    rcases le_total 0 L with hL | hL
    · rw [abs_of_nonneg hL] at hglass hgw
      linarith only [hpos, hp, hair, hglass, hgw, h18,
        mul_le_mul_of_nonneg_left hwv hL, mul_nonpos_of_nonpos_of_nonneg hlo (add_nonneg hw0 hv0)]
    · rw [abs_of_nonpos hL] at hglass hgw
      linarith only [hpos, hp, hair, hglass, hgw, h18,
        mul_le_mul_of_nonneg_right hl (add_nonneg hw0 hv0)]
  · rw [abs_of_nonpos ha] at hair ⊢
    have hn : -(3 + G - L) ≤ hi - 3.5 := by linarith only [hh, hg]
    linarith only [hneg, he, hair, mul_le_mul_of_nonneg_right hn hv0]

/-- The entire position and signed length table for the three physical
slots, given the entry and slope bounds. V₁,V₂ are the air slopes.
The formulas for p₂,p₃ are the signed position updates. -/
theorem snell_position_table {p₁ p₂ p₃ u₁ u₂ u₃ W₁ W₂ W₃ V₁ V₂ : E}
    {L₁ L₂ L₃ G : ℝ}
    (hp : ‖p₁‖ ≤ 7.4) (hg : 0.5 ≤ G) (hG : G ≤ 15)
    (hu₁ : ‖u₁‖ ≤ 0.325) (hu₂ : ‖u₂‖ ≤ 0.325) (hu₃ : ‖u₃‖ ≤ 0.325)
    (hw₁ : ‖W₁‖ ≤ 0.05 / 0.998) (hw₂ : ‖W₂‖ ≤ 0.238 / 0.971)
    (hw₃ : ‖W₃‖ ≤ 0.445 / 0.895)
    (hv₁ : ‖V₁‖ ≤ 0.238 / 0.971) (hv₂ : ‖V₂‖ ≤ 0.445 / 0.895)
    (hl₁ : L₁ = (3 + ⟪u₁, p₁⟫) / (1 - ⟪u₁, W₁⟫))
    (hl₂ : L₂ = (3 + ⟪u₂, p₂⟫) / (1 - ⟪u₂, W₂⟫))
    (hl₃ : L₃ = (3 + ⟪u₃, p₃⟫) / (1 - ⟪u₃, W₃⟫))
    (hp₂ : p₂ = p₁ + L₁ • W₁ + (3 + G - L₁) • V₁)
    (hp₃ : p₃ = p₂ + L₂ • W₂ + (3 + G - L₂) • V₂) :
    (0 ≤ L₁ ∧ L₁ ≤ 5.5 ∧ ‖p₁ + L₁ • W₁‖ ≤ 7.7) ∧ ‖p₂‖ ≤ 11.9 ∧
    (-0.95 ≤ L₂ ∧ L₂ ≤ 7.47 ∧ ‖p₂ + L₂ • W₂‖ ≤ 13.8) ∧ ‖p₃‖ ≤ 21.7 ∧
    (-4.84 ≤ L₃ ∧ L₃ ≤ 12 ∧ ‖p₃ + L₃ • W₃‖ ≤ 27.7) := by
  have h₁ := snell_glass_bound (lo := 0) (hi := 5.5) (R := 7.7) hl₁ hu₁ hp hw₁
    (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
  have h₂ : ‖p₂‖ ≤ 11.9 := by
    rw [hp₂]
    exact snell_gap_bound hp hw₁ hv₁ (by norm_num) hg hG h₁.1 h₁.2.1 (by norm_num)
      h₁.2.2 (by norm_num) (by norm_num)
  have h₃ := snell_glass_bound (lo := -0.95) (hi := 7.47) (R := 13.8) hl₂ hu₂ h₂ hw₂
    (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
  have h₄ : ‖p₃‖ ≤ 21.7 := by
    rw [hp₃]
    exact snell_gap_bound h₂ hw₂ hv₂ (by norm_num) hg hG h₃.1 h₃.2.1 (by norm_num)
      h₃.2.2 (by norm_num) (by norm_num)
  exact ⟨h₁, h₂, h₃, h₄, snell_glass_bound hl₃ hu₃ h₄ hw₃ (by norm_num) (by norm_num)
    (by norm_num) (by norm_num) (by norm_num) (by norm_num)⟩

end PhaseScan

#print axioms PhaseScan.snell_transport
#print axioms PhaseScan.snell_momentum
#print axioms PhaseScan.snell_gain
#print axioms PhaseScan.snell_slope_pairing
#print axioms PhaseScan.snell_slope_range
#print axioms PhaseScan.snell_source
#print axioms PhaseScan.snell_origin
#print axioms PhaseScan.snell_origin_bounds
#print axioms PhaseScan.snell_last_transfer
#print axioms PhaseScan.snell_two_transfers
#print axioms PhaseScan.snell_column_nonzero
#print axioms PhaseScan.snell_positive_pairing
#print axioms PhaseScan.snell_slope_bounds
#print axioms PhaseScan.snell_transfer_of_update
#print axioms PhaseScan.snell_gain_constants
#print axioms PhaseScan.snell_correction_small
#print axioms PhaseScan.snell_correction_large
#print axioms PhaseScan.snell_correction_constants
#print axioms PhaseScan.snell_interpolate
#print axioms PhaseScan.snell_glass_bound
#print axioms PhaseScan.snell_gap_bound
#print axioms PhaseScan.snell_position_table
