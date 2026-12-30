import HalfStep

/-!
Rounded winding targets and sharp asymptotic upper coefficients.
See SharpRate.md §3. The step and representative assumptions are the
same as in half_rigidity. A smaller step is valid as well, including
when the actual length ratio is one.
-/

namespace PhaseScan
open Filter Topology
open scoped RealInnerProductSpace

variable {r c m b : ℝ}

/-- Round the continuous minimizer to the nearest positive half-integer. -/
theorem nearest_half (q : ℝ) (hq : 0 ≤ q) :
    |((⌊q⌋₊:ℝ) + 1/2) - q| ≤ 1/2 := by
  apply abs_le.mpr
  constructor <;> linarith [Nat.floor_le hq,Nat.lt_floor_add_one q]

/-- Square completion retains the quadratic error from rounding.
The coefficient on the right is relative to c √(1−r²)/r. -/
theorem rounded_shift (hc : 1/2 ≤ c) (hr : 0 < r) (hlt : r < 1)
    (hm : 1/2 ≤ m)
    (hd : |m - Real.sqrt ((c^2/r^2-1/4)/(1-r^2))| ≤ 1/2)
    (hb : b = ((1-r^2)*m + (c^2/r^2-1/4)/m)/2) :
    b ≤ (c*Real.sqrt (1-r^2)/r) *
      (Real.sqrt (1-r^2/(4*c^2)) + r*Real.sqrt (1-r^2)/(8*c*m)) := by
  let η := 1-r^2
  let a := c^2/r^2-1/4
  let q := Real.sqrt (a/η)
  have hm0 : 0 < m := by linarith
  have hc0 : 0 < c := by linarith
  have hη : 0 < η := by unfold η; nlinarith
  have ht : r^2 ≤ 4*c^2 := by nlinarith [sq_nonneg (c-1/2)]
  have ha : 0 ≤ a := sub_nonneg.mpr ((le_div_iff₀ (sq_pos_of_pos hr)).mpr (by linarith))
  have hu : 0 ≤ 1-r^2/(4*c^2) :=
    sub_nonneg.mpr ((div_le_iff₀ (by positivity)).mpr (by linarith))
  have hq : q^2 = a/η := Real.sq_sqrt (div_nonneg ha hη.le)
  have hqa : q^2 * η = a := (eq_div_iff hη.ne').mp hq
  have hq0 : 0 ≤ q := Real.sqrt_nonneg _
  have he : η*q = c*Real.sqrt η/r * Real.sqrt (1-r^2/(4*c^2)) := by
    apply (sq_eq_sq₀ (by positivity) (by positivity)).mp
    rw [mul_pow,hq,mul_pow,div_pow,mul_pow,Real.sq_sqrt hη.le,Real.sq_sqrt hu]
    unfold a
    field_simp
  have hb' : b = η*q + η*(m-q)^2/(2*m) := by
    change b = (η*m + a/m)/2 at hb
    rw [hb,← hqa]
    field_simp
    ring
  have hdist : (m-q)^2 ≤ (1/2:ℝ)^2 := by
    rw [← sq_abs]
    exact pow_le_pow_left₀ (abs_nonneg _) hd 2
  calc
    b = η*q + η*(m-q)^2/(2*m) := hb'
    _ ≤ η*q + η*(1/2)^2/(2*m) := by
      exact add_le_add (le_refl _) (div_le_div_of_nonneg_right
        (mul_le_mul_of_nonneg_left hdist hη.le) (by positivity))
    _ = (c*Real.sqrt η/r) *
      (Real.sqrt (1-r^2/(4*c^2)) + r*Real.sqrt η/(8*c*m)) := by
      rw [he,mul_add]
      congr 1
      field_simp
      nlinarith only [Real.sq_sqrt hη.le]

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
variable {B : Set E} {g : E → ℝ} {z : E} {D : ℝ}
variable {Y : Type*} [PseudoMetricSpace Y] {F : E → Y} {K : ℝ}

/-- A uniform bound at a fixed ratio, using the nearest half-integer. -/
theorem rounded_rigidity
    (hB : Convex ℝ B)
    (line : ∀ x ∈ B, ∀ a : ℝ, x + a • z ∈ B)
    (reps : Representatives B g z D)
    (step : ∀ x ∈ B, ∀ y ∈ B, ‖y - x‖ ≤ r * ‖z‖ → g y - g x ≤ 1)
    (cont : ContinuousOn g B)
    (hz : 0 < ‖z‖) (hr : 0 < r) (hlt : r < 1)
    (hc : 1/2 ≤ c) (hD : D = c*‖z‖)
    (hK : 0 ≤ K)
    (lip : ∀ u ∈ B, ∀ t : ℝ, dist (F u) (F (u+t • z)) ≤ K * (|t| * ‖z‖))
    (factor : ∀ u ∈ B, ∀ v ∈ B, g u = g v → F u = F v)
    {x y : E} (hx : x ∈ B) (hy : y ∈ B) (hxy : ⟪y - x, z⟫ = 0) :
    dist (F x) (F y) ≤ K * (D * Real.sqrt (1-r^2) / r) *
      (Real.sqrt (1-r^2/(4*c^2)) + Real.sqrt (1-r^2)/2) := by
  let q := Real.sqrt ((c^2/r^2-1/4)/(1-r^2))
  let m : ℝ := (⌊q⌋₊:ℝ) + 1/2
  let b := ((1-r^2)*m + (c^2/r^2-1/4)/m)/2
  have hm : 1/2 ≤ m := le_add_of_nonneg_left (Nat.cast_nonneg _)
  have hm0 : 0 < m := by linarith
  have hc0 : 0 < c := by linarith
  have hdist : |m-q| ≤ 1/2 := nearest_half q (Real.sqrt_nonneg _)
  have hshift := rounded_shift hc hr hlt hm hdist (b:=b) rfl
  have hhalf : dist (F x) (F y) ≤ K * (b * ‖z‖) :=
    half_rigidity hB line reps step cont (k:=⌊q⌋₊) (m:=m) rfl hz hr hlt
      hc hD rfl hK lip factor hx hy hxy
  have haux : r ≤ 4*c*m := by nlinarith [mul_nonneg (sub_nonneg.mpr hc) (sub_nonneg.mpr hm)]
  have herr : r*Real.sqrt (1-r^2)/(8*c*m) ≤ Real.sqrt (1-r^2)/2 := by
    apply (div_le_iff₀ (by positivity)).mpr
    nlinarith only [mul_le_mul_of_nonneg_right haux (Real.sqrt_nonneg (1-r^2))]
  rw [hD]
  apply hhalf.trans
  calc
    K * (b * ‖z‖) ≤ K * ((c*Real.sqrt (1-r^2)/r *
        (Real.sqrt (1-r^2/(4*c^2)) + Real.sqrt (1-r^2)/2)) * ‖z‖) := by
      apply mul_le_mul_of_nonneg_left _ hK
      apply mul_le_mul_of_nonneg_right _ hz.le
      exact hshift.trans (mul_le_mul_of_nonneg_left (add_le_add (le_refl _) herr) (by positivity))
    _ = _ := by ring

/-- In the regime D < W take ρ = L/W. Subdivision is required only for
steps of length at most L, including when L equals the actual period. -/
theorem winding_rigidity {ρ W : ℝ}
    (hB : Convex ℝ B)
    (line : ∀ x ∈ B, ∀ a : ℝ, x + a • z ∈ B)
    (reps : Representatives B g z D)
    (step : ∀ x ∈ B, ∀ y ∈ B, ‖y - x‖ ≤ ρ * W → g y - g x ≤ 1)
    (cont : ContinuousOn g B)
    (hz : 0 < ‖z‖) (hρ : 0 < ρ) (hlt : ρ < 1)
    (hD : D < W) (hP : ‖z‖ ≤ W) (hW : W ≤ 2*D) (hL : ρ*W ≤ ‖z‖)
    (hK : 0 ≤ K)
    (lip : ∀ u ∈ B, ∀ t : ℝ, dist (F u) (F (u+t • z)) ≤ K * (|t| * ‖z‖))
    (factor : ∀ u ∈ B, ∀ v ∈ B, g u = g v → F u = F v)
    {x y : E} (hx : x ∈ B) (hy : y ∈ B) (hxy : ⟪y - x, z⟫ = 0) :
    dist (F x) (F y) ≤ K * (D * Real.sqrt (1-ρ^2) / ρ) *
      (Real.sqrt (1-ρ^2/4) + Real.sqrt (1-ρ^2)/2) := by
  let c := D/‖z‖
  have hc : 1/2 ≤ c := (le_div_iff₀ hz).mpr (by linarith)
  have hc0 : 0 < c := by linarith
  have hD' : D = c*‖z‖ := (div_mul_cancel₀ D hz.ne').symm
  have hD0 : 0 < D := by linarith
  have hlt' : c*ρ < 1 := by
    apply lt_of_mul_lt_mul_right _ hz.le
    rw [mul_right_comm,← hD',one_mul,mul_comm]
    exact (mul_lt_mul_of_pos_left hD hρ).trans_le hL
  let r := max ρ (c*ρ)
  have hρr : ρ ≤ r := le_max_left _ _
  have hcr : c*ρ ≤ r := le_max_right _ _
  have hr : 0 < r := hρ.trans_le hρr
  have hr1 : r < 1 := max_lt hlt hlt'
  have hs : r * ‖z‖ ≤ ρ * W := by
    rcases le_total ρ (c*ρ) with h | h
    · rw [show r = c*ρ from max_eq_right h, mul_right_comm,← hD',mul_comm]
      exact mul_le_mul_of_nonneg_left hD.le hρ.le
    · rw [show r = ρ from max_eq_left h]
      exact mul_le_mul_of_nonneg_left hP hρ.le
  have small : ∀ u ∈ B, ∀ v ∈ B, ‖v-u‖ ≤ r*‖z‖ → g v - g u ≤ 1 :=
    fun u hu v hv h => step u hu v hv (h.trans hs)
  have hsr : Real.sqrt (1-r^2) ≤ Real.sqrt (1-ρ^2) :=
    Real.sqrt_le_sqrt (by nlinarith only [pow_le_pow_left₀ hρ.le hρr 2])
  have hp : Real.sqrt (1-r^2/(4*c^2)) ≤ Real.sqrt (1-ρ^2/4) := by
    apply Real.sqrt_le_sqrt
    apply sub_le_sub_left
    apply (le_div_iff₀ (by positivity)).mpr
    nlinarith only [pow_le_pow_left₀ (mul_nonneg hc0.le hρ.le) hcr 2]
  apply (rounded_rigidity hB line reps small cont hz hr hr1 hc hD' hK lip factor hx hy hxy).trans
  refine mul_le_mul ?_ ?_ (by positivity) (by positivity)
  · apply mul_le_mul_of_nonneg_left _ hK
    exact (div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_left hsr hD0.le) hr.le).trans
      (div_le_div_of_nonneg_left (by positivity) hρ hρr)
  · exact add_le_add hp (div_le_div_of_nonneg_right hsr (by norm_num))

/-- A common limiting estimate used for fixed c and for the variable
regime D < W (using c = 1 in the latter scalar envelope). -/
theorem envelope_limit (c : ℝ) :
    Tendsto (fun r : ℝ => Real.sqrt (1-r^2/(4*c^2)) + Real.sqrt (1-r^2)/2)
      (𝓝[<] 1) (𝓝 (Real.sqrt (1-1/(4*c^2)))) := by
  have hc : Continuous (fun r : ℝ => Real.sqrt (1-r^2/(4*c^2)) + Real.sqrt (1-r^2)/2) := by
    fun_prop
  simpa [ContinuousWithinAt] using (hc.continuousAt (x := (1:ℝ))).continuousWithinAt (s := Set.Iio 1)

theorem winding_limit :
    Tendsto (fun ρ : ℝ => Real.sqrt (1-ρ^2/4) + Real.sqrt (1-ρ^2)/2)
      (𝓝[<] 1) (𝓝 (Real.sqrt 3 / 2)) := by
  have h : Real.sqrt (1-1/4) = Real.sqrt 3 / 2 := by
    rw [show (1:ℝ)-1/4=3/4 by norm_num,Real.sqrt_div (by norm_num)]
    rw [show (4:ℝ) = 2^2 by norm_num, Real.sqrt_sq (by norm_num : (0:ℝ) ≤ 2)]
  simpa only [one_pow,mul_one,h] using envelope_limit 1

/-- The sharp fixed-c upper coefficient, uniform over all maps and
transverse pairs satisfying the step and representative assumptions. -/
theorem fixed_ratio_asymptotic (hc : 1/2 ≤ c) {ε : ℝ} (hε : 0 < ε) :
    ∀ᶠ r : ℝ in 𝓝[<] 1,
    ∀ {B : Set E} {g : E → ℝ} {z : E} {D : ℝ} {F : E → Y} {K : ℝ},
    Convex ℝ B →
    (∀ x ∈ B, ∀ a : ℝ, x + a • z ∈ B) →
    Representatives B g z D →
    (∀ x ∈ B, ∀ y ∈ B, ‖y - x‖ ≤ r * ‖z‖ → g y - g x ≤ 1) →
    ContinuousOn g B → 0 < ‖z‖ → D = c*‖z‖ → 0 ≤ K →
    (∀ u ∈ B, ∀ t : ℝ, dist (F u) (F (u+t • z)) ≤ K * (|t| * ‖z‖)) →
    (∀ u ∈ B, ∀ v ∈ B, g u = g v → F u = F v) →
    ∀ x ∈ B, ∀ y ∈ B, ⟪y - x, z⟫ = 0 →
    dist (F x) (F y) ≤ K * (D * Real.sqrt (1-r^2) / r) *
      (Real.sqrt (1-1/(4*c^2)) + ε) := by
  have h := (envelope_limit c).eventually_lt_const (lt_add_of_pos_right _ hε)
  filter_upwards [h,Ioo_mem_nhdsLT (show (0:ℝ)<1 by norm_num)] with r hnear hmem
  intro B g z D F K hB line reps step cont hz hD hK lip factor x hx y hy hxy
  have hr : 0 < r := hmem.1
  have hD0 : 0 < D := by rw [hD]; exact mul_pos (by linarith) hz
  apply (rounded_rigidity hB line reps step cont hz hr hmem.2 hc hD hK lip factor hx hy hxy).trans
  exact mul_le_mul_of_nonneg_left hnear.le (by positivity)

/-- The uniform √3/2 upper coefficient as L/W approaches one from below.
No lower bound on W−D or gap between the two shortest dual lengths is assumed. -/
theorem winding_asymptotic {ε : ℝ} (hε : 0 < ε) :
    ∀ᶠ ρ : ℝ in 𝓝[<] 1,
    ∀ {B : Set E} {g : E → ℝ} {z : E} {D W : ℝ} {F : E → Y} {K : ℝ},
    Convex ℝ B →
    (∀ x ∈ B, ∀ a : ℝ, x + a • z ∈ B) →
    Representatives B g z D →
    (∀ x ∈ B, ∀ y ∈ B, ‖y - x‖ ≤ ρ * W → g y - g x ≤ 1) →
    ContinuousOn g B → 0 < ‖z‖ → D < W → ‖z‖ ≤ W → W ≤ 2*D →
    ρ*W ≤ ‖z‖ → 0 ≤ K →
    (∀ u ∈ B, ∀ t : ℝ, dist (F u) (F (u+t • z)) ≤ K * (|t| * ‖z‖)) →
    (∀ u ∈ B, ∀ v ∈ B, g u = g v → F u = F v) →
    ∀ x ∈ B, ∀ y ∈ B, ⟪y - x, z⟫ = 0 →
    dist (F x) (F y) ≤ K * (D * Real.sqrt (1-ρ^2) / ρ) *
      (Real.sqrt 3 / 2 + ε) := by
  have h := winding_limit.eventually_lt_const (lt_add_of_pos_right _ hε)
  filter_upwards [h,Ioo_mem_nhdsLT (show (0:ℝ)<1 by norm_num)] with ρ hnear hmem
  intro B g z D W F K hB line reps step cont hz hD hP hW hL hK lip factor x hx y hy hxy
  have hρ : 0 < ρ := hmem.1
  have hD0 : 0 < D := by linarith
  apply (winding_rigidity hB line reps step cont hz hρ hmem.2
    hD hP hW hL hK lip factor hx hy hxy).trans
  exact mul_le_mul_of_nonneg_left hnear.le (by positivity)

end PhaseScan

#print axioms PhaseScan.nearest_half
#print axioms PhaseScan.rounded_shift
#print axioms PhaseScan.rounded_rigidity
#print axioms PhaseScan.winding_rigidity
#print axioms PhaseScan.envelope_limit
#print axioms PhaseScan.winding_limit
#print axioms PhaseScan.fixed_ratio_asymptotic
#print axioms PhaseScan.winding_asymptotic
