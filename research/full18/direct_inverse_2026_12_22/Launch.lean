import PhysicalPairing
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Bounds
import Mathlib.Analysis.Real.Pi.Bounds

/-! Source and angle bounds for the December prior. Angles are in radians.
The physical source sits 6 mm before the first plane. -/
namespace PhaseScan
open Real
noncomputable section

/-- Offset b and independent transverse slope components t at the source. -/
def sourceBeam (b t : XY) : BeamState :=
  ⟨stepVec b 6 t, (t.1 / √(1+dp t t), t.2 / √(1+dp t t))⟩

theorem source_bounds {b t : XY} (hbx : |b.1| ≤ 5) (hby : |b.2| ≤ 5)
    (htx : |t.1| ≤ 0.035) (hty : |t.2| ≤ 0.035) :
    len (sourceBeam b t).p ≤ 7.4 ∧ len (sourceBeam b t).q ≤ 0.05 := by
  have hsq {x y : ℝ} (h : |x| ≤ y) : x^2 ≤ y^2 := by
    simpa using pow_le_pow_left₀ (abs_nonneg x) h 2
  have h₁ : |b.1+6*t.1| ≤ 5.21 := abs_le.mpr (by
    constructor <;> linarith [(abs_le.mp hbx).1, (abs_le.mp hbx).2,
      (abs_le.mp htx).1, (abs_le.mp htx).2])
  have h₂ : |b.2+6*t.2| ≤ 5.21 := abs_le.mpr (by
    constructor <;> linarith [(abs_le.mp hby).1, (abs_le.mp hby).2,
      (abs_le.mp hty).1, (abs_le.mp hty).2])
  constructor
  · rw [← sq_le_sq₀ (len_nonneg _) (by norm_num : (0:ℝ) ≤ 7.4), len_sq]
    simp only [sourceBeam, stepVec, dp]
    nlinarith only [hsq h₁, hsq h₂]
  · rw [← sq_le_sq₀ (len_nonneg _) (by norm_num : (0:ℝ) ≤ 0.05), len_sq]
    have ht : 0 ≤ dp t t := by rw [← len_sq]; positivity
    have hh : 1 ≤ √(1+dp t t) := by
      nlinarith [Real.sq_sqrt (show 0 ≤ 1+dp t t by positivity), Real.sqrt_nonneg (1+dp t t)]
    have bound {u : ℝ} (hu : |u| ≤ 0.035) :
        |u / √(1+dp t t)| ≤ 0.035 := by
      rw [abs_div, abs_of_nonneg (Real.sqrt_nonneg _), div_le_iff₀ (by linarith : 0 < √(1+dp t t))]
      linarith
    change (t.1 / √(1+dp t t)) * (t.1 / √(1+dp t t)) +
      (t.2 / √(1+dp t t)) * (t.2 / √(1+dp t t)) ≤ _
    nlinarith only [hsq (bound htx), hsq (bound hty)]

/-- The unrounded position and momentum for a permitted source satisfy the
entry bounds of the signed-travel theorems. Both air gaps are G. -/
theorem december_hardware {b t : XY} (hbx : |b.1| ≤ 5) (hby : |b.2| ≤ 5)
    (htx : |t.1| ≤ 0.035) (hty : |t.2| ≤ 0.035)
    {n₁ n₂ n₃ r₁ r₂ r₃ G d : ℝ}
    (hn₁ : 1 ≤ n₁ ∧ n₁ ≤ 1.55) (hn₂ : 1 ≤ n₂ ∧ n₂ ≤ 1.55)
    (hn₃ : 1 ≤ n₃ ∧ n₃ ≤ 1.55)
    (hr₁ : 0 ≤ r₁ ∧ r₁ ≤ 0.325) (hr₂ : 0 ≤ r₂ ∧ r₂ ≤ 0.325)
    (hr₃ : 0 ≤ r₃ ∧ r₃ ≤ 0.325)
    (hG : 0.5 ≤ G ∧ G ≤ 15) (hd : 20 ≤ d ∧ d ≤ 200) :
    Hardware ⟨n₁,r₁,G⟩ ⟨n₂,r₂,G⟩ ⟨n₃,r₃,d⟩ (sourceBeam b t) := by
  obtain ⟨hp,hq⟩ := source_bounds hbx hby htx hty
  exact ⟨⟨hn₁.1,hn₁.2,hr₁⟩, ⟨hn₂.1,hn₂.2,hr₂⟩, ⟨hn₃.1,hn₃.2,hr₃⟩,
    hp,hq,rfl,hG.1,hG.2,hd.1⟩

/-- The independent two-degree tilt limit on either axis. -/
theorem december_tilt {x : ℝ} (hx : |x| ≤ 2*π/180) : |tan x| ≤ 0.035 := by
  have ha : |x| ≤ 0.03491 := by linarith [Real.pi_lt_d4]
  have hs : x^2 ≤ 0.03491^2 := by
    simpa using pow_le_pow_left₀ (abs_nonneg x) ha 2
  have hc : 0.999 ≤ cos x := by linarith [Real.one_sub_sq_div_two_le_cos (x := x)]
  rw [Real.tan_eq_sin_div_cos, abs_div, abs_of_pos (by linarith : 0 < cos x),
    div_le_iff₀ (by linarith : 0 < cos x)]
  linarith [Real.abs_sin_le_abs (x := x)]

/-- A nonnegative wedge angle of at most 18 degrees. The exact value
of cos(π/5) bounds cos²(π/10) tightly enough for the rational cap. -/
theorem december_wedge {x : ℝ} (hx : 0 ≤ x ∧ x ≤ 18*π/180) :
    0 ≤ tan x ∧ tan x ≤ 0.325 := by
  have h₁ : x ≤ π/10 := by linarith [hx.2]
  have h₂ : π/10 < π/2 := by linarith [Real.pi_pos]
  have h₃ : π/10 ∈ Set.Ioo (-(π/2)) (π/2) := ⟨by linarith [Real.pi_pos], h₂⟩
  have h₄ : x ∈ Set.Ioo (-(π/2)) (π/2) := ⟨by linarith [Real.pi_pos,hx.1], h₁.trans_lt h₂⟩
  refine ⟨Real.tan_nonneg_of_nonneg_of_le_pi_div_two hx.1 h₄.2.le,
    (Real.strictMonoOn_tan.monotoneOn h₄ h₃ h₁).trans ?_⟩
  have ht : 0 ≤ tan (π/10) := Real.tan_nonneg_of_nonneg_of_le_pi_div_two
    (by positivity) h₂.le
  have hc := Real.cos_pos_of_mem_Ioo h₃
  have h5 : 2.236 ≤ √(5:ℝ) := by
    nlinarith [Real.sq_sqrt (show (0:ℝ) ≤ 5 by norm_num), Real.sqrt_nonneg (5:ℝ)]
  have he := Real.cos_sq (π/10)
  rw [show 2*(π/10) = π/5 by ring, Real.cos_pi_div_five] at he
  rw [← sq_le_sq₀ ht (by norm_num : (0:ℝ) ≤ 0.325), Real.tan_eq_sin_div_cos, div_pow,
    div_le_iff₀ (sq_pos_of_pos hc)]
  linarith [Real.sin_sq_add_cos_sq (π/10)]

/-- Direct entry into the physical hardware hypotheses using only the
source offsets and the original angular, index and distance limits. -/
theorem december_hardware_angles {b tilt : XY} (hbx : |b.1| ≤ 5) (hby : |b.2| ≤ 5)
    (htx : |tilt.1| ≤ 2*π/180) (hty : |tilt.2| ≤ 2*π/180)
    {n₁ n₂ n₃ α₁ α₂ α₃ G d : ℝ}
    (hn₁ : 1 ≤ n₁ ∧ n₁ ≤ 1.55) (hn₂ : 1 ≤ n₂ ∧ n₂ ≤ 1.55)
    (hn₃ : 1 ≤ n₃ ∧ n₃ ≤ 1.55)
    (ha₁ : 0 ≤ α₁ ∧ α₁ ≤ 18*π/180) (ha₂ : 0 ≤ α₂ ∧ α₂ ≤ 18*π/180)
    (ha₃ : 0 ≤ α₃ ∧ α₃ ≤ 18*π/180)
    (hG : 0.5 ≤ G ∧ G ≤ 15) (hd : 20 ≤ d ∧ d ≤ 200) :
    Hardware ⟨n₁,tan α₁,G⟩ ⟨n₂,tan α₂,G⟩ ⟨n₃,tan α₃,d⟩
      (sourceBeam b (tan tilt.1,tan tilt.2)) :=
  december_hardware (t := (tan tilt.1,tan tilt.2)) hbx hby
    (december_tilt htx) (december_tilt hty) hn₁ hn₂ hn₃
    (december_wedge ha₁) (december_wedge ha₂) (december_wedge ha₃) hG hd

end
end PhaseScan

#print axioms PhaseScan.source_bounds
#print axioms PhaseScan.december_hardware
#print axioms PhaseScan.december_tilt
#print axioms PhaseScan.december_wedge
#print axioms PhaseScan.december_hardware_angles
