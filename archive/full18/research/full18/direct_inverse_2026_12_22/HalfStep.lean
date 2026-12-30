import Rigidity

/-!
A refinement of the transverse displacement bound using the integer
separation of a winding number from a half-integer. See SharpRate.md.
-/

namespace PhaseScan
open scoped RealInnerProductSpace

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
variable {B : Set E} {g : E → ℝ} {z : E} {D r b m : ℝ}

theorem half_gap (n k : ℤ) : (1:ℝ)/4 ≤ ((n:ℝ) - ((k:ℝ)+1/2))^2 := by
  by_cases h : n ≤ k
  · have a : (n:ℝ) ≤ (k:ℝ) := by exact_mod_cast h
    nlinarith only [a, sq_nonneg ((k:ℝ) - n)]
  · have a : (k:ℝ)+1 ≤ (n:ℝ) := by exact_mod_cast (show k+1 ≤ n by omega)
    nlinarith only [a, sq_nonneg ((n:ℝ) - k - 1)]

/-- A displaced ball center and a half-integer winding target. -/
theorem half_cover {d : E} {n k : ℤ} (hm : m = (k:ℝ) + 1/2)
    (hz : 0 < ‖z‖) (hr : 0 < r)
    (hD : D < (b + r^2*m) * ‖z‖)
    (sc : D^2 ≤ r^2 * (2*m*b - (1-r^2)*m^2 + 1/4) * ‖z‖^2)
    (hproj : ⟪d,z⟫ = (n:ℝ) * ‖z‖^2)
    (hclose : ‖d - (b + r^2*m) • z‖ ≤ D) :
    0 < n ∧ ‖d - b • z‖ ≤ (n:ℝ) * (r * ‖z‖) := by
  have expand (a : ℝ) : ‖d - a • z‖ ^ 2 =
      ‖d‖ ^ 2 - 2 * a * (n:ℝ) * ‖z‖ ^ 2 + a ^ 2 * ‖z‖ ^ 2 := by
    rw [norm_sub_sq_real, real_inner_smul_right, hproj, norm_smul,
        Real.norm_eq_abs, mul_pow, sq_abs]
    ring
  have hd := pow_le_pow_left₀ (norm_nonneg _) hclose 2
  rw [expand] at hd
  have hN : 0 < (n:ℝ) := by
    have hs : 0 < b + r^2*m := pos_of_mul_pos_left
      ((norm_nonneg _).trans_lt (hclose.trans_lt hD)) hz.le
    have hstrict := pow_lt_pow_left₀ hD ((norm_nonneg _).trans hclose) (by decide : 2 ≠ 0)
    rw [mul_pow] at hstrict
    by_contra! hn
    have hneg : 2 * (b + r^2*m) * (n:ℝ) * ‖z‖^2 ≤ 0 :=
      mul_nonpos_of_nonpos_of_nonneg
        (mul_nonpos_of_nonneg_of_nonpos (by positivity) hn) (sq_nonneg _)
    linarith only [hd,hstrict,hneg,sq_nonneg ‖d‖]
  refine ⟨by exact_mod_cast hN, ?_⟩
  rw [← sq_le_sq₀ (norm_nonneg _) (show 0 ≤ (n:ℝ) * (r * ‖z‖) by positivity), expand]
  have gap : (1:ℝ)/4 ≤ ((n:ℝ) - m)^2 := hm.symm ▸ half_gap n k
  linear_combination hd + sc + (r * ‖z‖)^2 * gap

theorem half_upper (hB : Convex ℝ B)
    (line : ∀ x ∈ B, ∀ a : ℝ, x + a • z ∈ B)
    (reps : Representatives B g z D)
    (step : ∀ x ∈ B, ∀ y ∈ B, ‖y - x‖ ≤ r * ‖z‖ → g y - g x ≤ 1)
    {k : ℤ} (hm : m = (k:ℝ) + 1/2) (hz : 0 < ‖z‖) (hr : 0 < r)
    (hD : D < (b + r^2*m) * ‖z‖)
    (sc : D^2 ≤ r^2 * (2*m*b - (1-r^2)*m^2 + 1/4) * ‖z‖^2)
    {x y : E} (hx : x ∈ B) (hy : y ∈ B) (hxy : ⟪y - x, z⟫ = 0) :
    g y ≤ g (x + b • z) := by
  obtain ⟨p, n, hp, hg, hproj, hd⟩ := reps x hx y hy hxy (b + r^2*m)
  obtain ⟨hn, hlen⟩ := half_cover hm hz hr hD sc hproj hd
  have he : (n.toNat : ℝ) = (n : ℝ) := by
    rw [← Int.cast_natCast, Int.toNat_of_nonneg hn.le]
  rw [← sub_add_eq_sub_sub, ← he] at hlen
  have hi := step_bound hB step (line x hx b) hp n.toNat (by omega) hlen
  rw [he, hg] at hi
  linarith

/-- Exact lift matching for the refined radius. -/
theorem half_match (hB : Convex ℝ B)
    (line : ∀ x ∈ B, ∀ a : ℝ, x + a • z ∈ B)
    (reps : Representatives B g z D)
    (step : ∀ x ∈ B, ∀ y ∈ B, ‖y - x‖ ≤ r * ‖z‖ → g y - g x ≤ 1)
    (cont : ContinuousOn g B)
    {k : ℤ} (hm : m = (k:ℝ) + 1/2) (hz : 0 < ‖z‖) (hr : 0 < r) (hb : 0 ≤ b)
    (hD : D < (b + r^2*m) * ‖z‖)
    (sc : D^2 ≤ r^2 * (2*m*b - (1-r^2)*m^2 + 1/4) * ‖z‖^2)
    {x y : E} (hx : x ∈ B) (hy : y ∈ B) (hxy : ⟪y - x, z⟫ = 0) :
    ∃ t : ℝ, |t| ≤ b ∧ g (x + t • z) = g y := by
  have hi := half_upper hB line reps step hm hz hr hD sc hx hy hxy
  have hperp : ⟪(x + (-b) • z) - (y + (-b) • z), z⟫ = 0 := by
    rw [add_sub_add_right_eq_sub, ← neg_sub y x, inner_neg_left, hxy, neg_zero]
  have lo := half_upper hB line reps step hm hz hr hD sc
    (line y hy (-b)) (line x hx (-b)) hperp
  rw [show y + (-b) • z + b • z = y by module] at lo
  have hc : ContinuousOn (fun t : ℝ => g (x + t • z)) (Set.Icc (-b) b) := by
    apply cont.comp (f := fun t : ℝ => x + t • z) (by fun_prop)
    intro t _
    exact line x hx t
  obtain ⟨t, ht, htg⟩ := intermediate_value_Icc (neg_le_self hb) hc
    (show g y ∈ Set.Icc (g (x + (-b) • z)) (g (x + b • z)) from ⟨lo, hi⟩)
  exact ⟨t,abs_le.mpr ht,htg⟩

/-- The explicit half-integer formula has a positive step and a ball
center beyond the quotient diameter, even at the smallest half-integer. -/
theorem half_parameters {c : ℝ} (hc : 1/2 ≤ c) (hm : 1/2 ≤ m)
    (hr : 0 < r) (hlt : r < 1)
    (hb : b = ((1-r^2)*m + (c^2/r^2-1/4)/m)/2) :
    0 ≤ b ∧ c < b + r^2*m ∧ c^2 = r^2 * (2*m*b - (1-r^2)*m^2 + 1/4) := by
  have hm0 : 0 < m := by linarith
  have hr2 : r^2 < 1 := by nlinarith
  have eq : c^2 = r^2 * (2*m*b - (1-r^2)*m^2 + 1/4) := by
    rw [hb]
    field_simp
    ring
  have hpos : 0 ≤ b := by
    rw [hb]
    have hh : 0 ≤ c^2/r^2-1/4 := sub_nonneg.mpr
      ((le_div_iff₀ (sq_pos_of_pos hr)).mpr (by nlinarith [sq_nonneg (c-1/2)]))
    exact div_nonneg (add_nonneg (mul_nonneg (by linarith) hm0.le)
      (div_nonneg hh hm0.le)) (by norm_num)
  refine ⟨hpos, ?_,eq⟩
  have hstrict : 0 < (c-r^2*m)^2 + r^2*(m^2-1/4) := by
    rcases hm.eq_or_lt with he | h
    · rw [← he]
      have hh : 0 < c - r^2*(1/2) := by linarith
      nlinarith only [sq_pos_of_pos hh]
    · exact add_pos_of_nonneg_of_pos (sq_nonneg _) (mul_pos (sq_pos_of_pos hr) (by nlinarith))
  have hp : 0 < 2*m*r^2*(b+r^2*m-c) := by
    linear_combination hstrict + eq
  exact sub_pos.mp (pos_of_mul_pos_right hp (by positivity))

/-- The refined finite-ratio screen estimate. Here c is D / ‖z‖ and b
is the shift in turns. K only needs to bound the output on winding lines. -/
theorem half_rigidity {Y : Type*} [PseudoMetricSpace Y] {F : E → Y} {K c : ℝ}
    (hB : Convex ℝ B)
    (line : ∀ x ∈ B, ∀ a : ℝ, x + a • z ∈ B)
    (reps : Representatives B g z D)
    (step : ∀ x ∈ B, ∀ y ∈ B, ‖y - x‖ ≤ r * ‖z‖ → g y - g x ≤ 1)
    (cont : ContinuousOn g B)
    {k : ℕ} (hm : m = (k:ℝ) + 1/2) (hz : 0 < ‖z‖) (hr : 0 < r) (hlt : r < 1)
    (hc : 1/2 ≤ c) (hD : D = c*‖z‖)
    (hb : b = ((1-r^2)*m + (c^2/r^2-1/4)/m)/2)
    (hK : 0 ≤ K)
    (lip : ∀ u ∈ B, ∀ t : ℝ, dist (F u) (F (u+t • z)) ≤ K * (|t| * ‖z‖))
    (factor : ∀ u ∈ B, ∀ v ∈ B, g u = g v → F u = F v)
    {x y : E} (hx : x ∈ B) (hy : y ∈ B) (hxy : ⟪y - x, z⟫ = 0) :
    dist (F x) (F y) ≤ K * (b * ‖z‖) := by
  have hm' : 1/2 ≤ m := by rw [hm]; exact le_add_of_nonneg_left (by positivity)
  obtain ⟨hb0,hl,he⟩ := half_parameters hc hm' hr hlt hb
  have him : m = ((k : ℤ):ℝ)+1/2 := by simpa using hm
  have hd : D < (b+r^2*m)*‖z‖ := hD.trans_lt (mul_lt_mul_of_pos_right hl hz)
  have sc : D^2 ≤ r^2 * (2*m*b - (1-r^2)*m^2 + 1/4) * ‖z‖^2 := by
    rw [hD,mul_pow,he]
  obtain ⟨t,ht,hg⟩ := half_match hB line reps step cont him hz hr hb0 hd sc hx hy hxy
  rw [← factor _ (line x hx t) _ hy hg]
  exact (lip x hx t).trans (mul_le_mul_of_nonneg_left
    (mul_le_mul_of_nonneg_right ht hz.le) hK)

end PhaseScan

#print axioms PhaseScan.half_gap
#print axioms PhaseScan.half_cover
#print axioms PhaseScan.half_upper
#print axioms PhaseScan.half_match
#print axioms PhaseScan.half_parameters
#print axioms PhaseScan.half_rigidity
