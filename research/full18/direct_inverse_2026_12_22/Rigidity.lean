import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Analysis.Normed.Module.Convex
import Mathlib.Topology.Order.IntermediateValue
import Mathlib.Tactic.Abel
import Mathlib.Tactic.LinearCombination
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Module
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring
import Mathlib.Tactic.NormNum

/-!
Quantitative rigidity of lifted phase scans, 23 December 2026.
See rigidity.md for the geometric instantiation of the hypotheses.
This result is independent of the optical model.
-/

namespace PhaseScan

open scoped RealInnerProductSpace

theorem step_bound {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    {B : Set E} {g : E → ℝ} {L : ℝ}
    (hB : Convex ℝ B)
    (step : ∀ x ∈ B, ∀ y ∈ B, ‖y - x‖ ≤ L → g y - g x ≤ 1)
    {x y : E} (hx : x ∈ B) (hy : y ∈ B) (n : ℕ) (hn : 0 < n)
    (h : ‖y - x‖ ≤ (n : ℝ) * L) : g y - g x ≤ (n : ℝ) := by
  induction n generalizing x with
  | zero => omega
  | succ n ih =>
    rw [Nat.cast_succ] at h ⊢
    by_cases hn' : n = 0
    · subst n
      simpa using step x hx y hy (by simpa using h)
    have hden : 0 < (n : ℝ) + 1 := by positivity
    let t : ℝ := 1 / ((n : ℝ) + 1)
    have ht : 0 ≤ t := by unfold t; positivity
    have hs : 0 ≤ 1 - t := by
      apply sub_nonneg.mpr
      exact (div_le_iff₀ hden).mpr (by simp)
    have hmul : t * ((n : ℝ) + 1) = 1 := by
      unfold t
      field_simp
    let z := x + t • (y - x)
    have hz : z ∈ B := by
      have heq : z = (1 - t) • x + t • y := by unfold z; module
      rw [heq]
      exact hB hx hy hs ht (by ring)
    have hxz : ‖z - x‖ ≤ L := by
      rw [show z - x = t • (y - x) by unfold z; module,
          norm_smul, Real.norm_of_nonneg ht]
      exact (mul_le_mul_of_nonneg_left h ht).trans_eq (by rw [← mul_assoc, hmul, one_mul])
    have hzy : ‖y - z‖ ≤ (n : ℝ) * L := by
      have hrem : (1 - t) * ((n : ℝ) + 1) = n := by linarith
      rw [show y - z = (1 - t) • (y - x) by unfold z; module,
          norm_smul, Real.norm_of_nonneg hs]
      exact (mul_le_mul_of_nonneg_left h hs).trans_eq (by rw [← mul_assoc, hrem])
    linarith [step x hx z hz hxz, ih hz (Nat.pos_of_ne_zero hn') hzy]

/-- A lattice point in a ball centered on the winding axis yields a
positive winding number and a displacement bounded by that many steps. -/
theorem cover_bound {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    {d z : E} {r s N : ℝ} (hz : 0 < ‖z‖) (hr : 0 < r) (hlt : r < 1)
    (hs : 0 < s) (hproj : ⟪d, z⟫ = N * ‖z‖ ^ 2)
    (hclose : ‖d - s • z‖ ^ 2 ≤ r ^ 2 * (1 - r ^ 2) * s ^ 2 * ‖z‖ ^ 2) :
    0 < N ∧ ‖d - ((1 - r ^ 2) * s) • z‖ ≤ N * (r * ‖z‖) := by
  have expand (a : ℝ) : ‖d - a • z‖ ^ 2 =
      ‖d‖ ^ 2 - 2 * a * N * ‖z‖ ^ 2 + a ^ 2 * ‖z‖ ^ 2 := by
    rw [norm_sub_sq_real, real_inner_smul_right, hproj, norm_smul,
        Real.norm_eq_abs, mul_pow, sq_abs]
    ring
  rw [expand] at hclose
  have hN : 0 < N := by
    have hr2 : r ^ 2 < 1 := by nlinarith only [hr, hlt]
    have hsmall : r ^ 2 * (1 - r ^ 2) < 1 := by
      nlinarith only [hr2, sq_nonneg (r ^ 2)]
    have hstrict := mul_lt_mul_of_pos_right
      (mul_lt_mul_of_pos_right hsmall (sq_pos_of_pos hs)) (sq_pos_of_pos hz)
    by_contra! hn
    have hneg : 2 * s * N * ‖z‖ ^ 2 ≤ 0 :=
      mul_nonpos_of_nonpos_of_nonneg
        (mul_nonpos_of_nonneg_of_nonpos (by positivity) hn) (sq_nonneg _)
    linarith only [hclose, hstrict, hneg, sq_nonneg ‖d‖]
  refine ⟨hN, ?_⟩
  rw [← sq_le_sq₀ (norm_nonneg _) (show 0 ≤ N * (r * ‖z‖) by positivity), expand]
  linear_combination hclose + sq_nonneg (r * (N - s) * ‖z‖)

section
variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
variable {B : Set E} {g : E → ℝ} {z : E} {D r : ℝ}

/-- A representative of y can be chosen within D of each point of the
line through x. Its integer shift is the increment of the lifted phase. -/
def Representatives (B : Set E) (g : E → ℝ) (z : E) (D : ℝ) : Prop :=
  ∀ x ∈ B, ∀ y ∈ B, ⟪y - x, z⟫ = 0 → ∀ s : ℝ,
    ∃ (p : E) (n : ℤ), p ∈ B ∧ g p = g y + (n : ℝ) ∧
    ⟪p - x, z⟫ = (n : ℝ) * ‖z‖ ^ 2 ∧ ‖p - x - s • z‖ ≤ D

theorem upper_shift (hB : Convex ℝ B)
    (line : ∀ x ∈ B, ∀ a : ℝ, x + a • z ∈ B)
    (reps : Representatives B g z D)
    (step : ∀ x ∈ B, ∀ y ∈ B, ‖y - x‖ ≤ r * ‖z‖ → g y - g x ≤ 1)
    (hz : 0 < ‖z‖) (hr : 0 < r) (hlt : r < 1)
    {s : ℝ} (hs : 0 < s)
    (sc : D ^ 2 = r ^ 2 * (1 - r ^ 2) * s ^ 2 * ‖z‖ ^ 2)
    {x y : E} (hx : x ∈ B) (hy : y ∈ B) (hxy : ⟪y - x, z⟫ = 0) :
    g y ≤ g (x + ((1 - r ^ 2) * s) • z) := by
  obtain ⟨p, n, hp, hg, hproj, hd⟩ := reps x hx y hy hxy s
  have hd2 := pow_le_pow_left₀ (norm_nonneg _) hd 2
  rw [sc] at hd2
  obtain ⟨hn, hlen⟩ := cover_bound hz hr hlt hs hproj hd2
  have hnat : 0 < n := by exact_mod_cast hn
  have he : (n.toNat : ℝ) = (n : ℝ) := by
    rw [← Int.cast_natCast, Int.toNat_of_nonneg hnat.le]
  rw [← sub_add_eq_sub_sub, ← he] at hlen
  have hi := step_bound hB step (line x hx ((1 - r ^ 2) * s)) hp n.toNat
    (by omega) hlen
  rw [he, hg] at hi
  linarith

/-- Equal transverse phase can be reproduced on a short interval of the
winding line. This is an exact equality of the lift, prior to projection. -/
theorem match_shift (hB : Convex ℝ B)
    (line : ∀ x ∈ B, ∀ a : ℝ, x + a • z ∈ B)
    (reps : Representatives B g z D)
    (step : ∀ x ∈ B, ∀ y ∈ B, ‖y - x‖ ≤ r * ‖z‖ → g y - g x ≤ 1)
    (cont : ContinuousOn g B)
    (hz : 0 < ‖z‖) (hr : 0 < r) (hlt : r < 1) (hD : 0 < D)
    {x y : E} (hx : x ∈ B) (hy : y ∈ B) (hxy : ⟪y - x, z⟫ = 0) :
    ∃ t : ℝ, |t| * ‖z‖ ≤ D * Real.sqrt (1 - r ^ 2) / r ∧ g (x + t • z) = g y := by
  let a := Real.sqrt (1 - r ^ 2)
  have ha2 : 0 < 1 - r ^ 2 := by nlinarith
  have ha : 0 < a := Real.sqrt_pos.mpr ha2
  have he : a ^ 2 = 1 - r ^ 2 := Real.sq_sqrt ha2.le
  let s := D / (r * a * ‖z‖)
  have hs : 0 < s := by unfold s; positivity
  have hsc : D ^ 2 = r ^ 2 * (1 - r ^ 2) * s ^ 2 * ‖z‖ ^ 2 := by
    rw [← he]
    unfold s
    field_simp
  let h := (1 - r ^ 2) * s
  have hh : 0 < h := mul_pos ha2 hs
  have hi : g y ≤ g (x + h • z) :=
    upper_shift hB line reps step hz hr hlt hs hsc hx hy hxy
  have hperp : ⟪(x + (-h) • z) - (y + (-h) • z), z⟫ = 0 := by
    rw [add_sub_add_right_eq_sub, ← neg_sub y x, inner_neg_left, hxy, neg_zero]
  have lo := upper_shift hB line reps step hz hr hlt hs hsc
    (line y hy (-h)) (line x hx (-h)) hperp
  change g (x + (-h) • z) ≤ g (y + (-h) • z + h • z) at lo
  rw [show y + (-h) • z + h • z = y by module] at lo
  have hc : ContinuousOn (fun t : ℝ => g (x + t • z)) (Set.Icc (-h) h) := by
    apply cont.comp (f := fun t : ℝ => x + t • z) (by fun_prop)
    intro t _
    exact line x hx t
  have hl : g (x + (-h) • z) ≤ g y := lo
  obtain ⟨t, ht, htg⟩ := intermediate_value_Icc (by linarith : -h ≤ h) hc
    (show g y ∈ Set.Icc (g (x + (-h) • z)) (g (x + h • z)) from ⟨hl, hi⟩)
  refine ⟨t, ?_, htg⟩
  calc
    |t| * ‖z‖ ≤ h * ‖z‖ := mul_le_mul_of_nonneg_right (abs_le.mpr ht) hz.le
    _ = D * a / r := by
      unfold h
      rw [← he]
      unfold s
      field_simp

/-- Any K-Lipschitz observable constant on equal values of the lifted
phase obeys the same square-root estimate, in its own metric. -/
theorem image_bound {Y : Type*} [PseudoMetricSpace Y] {F : E → Y} {K : ℝ}
    (hB : Convex ℝ B)
    (line : ∀ x ∈ B, ∀ a : ℝ, x + a • z ∈ B)
    (reps : Representatives B g z D)
    (step : ∀ x ∈ B, ∀ y ∈ B, ‖y - x‖ ≤ r * ‖z‖ → g y - g x ≤ 1)
    (cont : ContinuousOn g B)
    (hz : 0 < ‖z‖) (hr : 0 < r) (hlt : r < 1) (hD : 0 < D)
    (hK : 0 ≤ K)
    (lip : ∀ u ∈ B, ∀ v ∈ B, dist (F u) (F v) ≤ K * ‖v - u‖)
    (factor : ∀ u ∈ B, ∀ v ∈ B, g u = g v → F u = F v)
    {x y : E} (hx : x ∈ B) (hy : y ∈ B) (hxy : ⟪y - x, z⟫ = 0) :
    dist (F x) (F y) ≤ K * (D * Real.sqrt (1 - r ^ 2) / r) := by
  obtain ⟨t, ht, he⟩ := match_shift hB line reps step cont hz hr hlt hD hx hy hxy
  rw [← factor _ (line x hx t) _ hy he]
  refine (lip x hx _ (line x hx t)).trans ?_
  rw [add_sub_cancel_left, norm_smul, Real.norm_eq_abs]
  exact mul_le_mul_of_nonneg_left ht hK

open Filter Topology

/-- The cover condition and the integer winding law imply the representative
property for every transversely separated pair. -/
theorem representatives_of_periods {Λ : Set E}
    (line : ∀ x ∈ B, ∀ a : ℝ, x + a • z ∈ B)
    (diam : ∀ x ∈ B, ∀ y ∈ B, ∃ v ∈ Λ, ‖y + v - x‖ ≤ D)
    (period : ∀ y ∈ B, ∀ v ∈ Λ, y + v ∈ B ∧ ∃ n : ℤ,
      g (y + v) = g y + (n : ℝ) ∧ ⟪v, z⟫ = (n : ℝ) * ‖z‖ ^ 2) :
    Representatives B g z D := by
  intro x hx y hy hxy s
  obtain ⟨v, hv, hd⟩ := diam _ (line x hx s) y hy
  obtain ⟨hp, n, hg, hi⟩ := period y hy v hv
  refine ⟨y + v, n, hp, hg, ?_, ?_⟩
  · rw [show y + v - x = y - x + v by abel, inner_add_left, hxy, zero_add, hi]
  · rw [← sub_add_eq_sub_sub]
    exact hd

/-- With the quotient diameter bound, the lattice increments and a
lower bound on the length required for one turn, the observable satisfies
the sharp-exponent estimate. This includes exact rigidity at r = 1. -/
theorem transverse_rigidity {Λ : Set E} {Y : Type*} [PseudoMetricSpace Y]
    {F : E → Y} {K : ℝ}
    (hB : Convex ℝ B)
    (line : ∀ x ∈ B, ∀ a : ℝ, x + a • z ∈ B)
    (diam : ∀ x ∈ B, ∀ y ∈ B, ∃ v ∈ Λ, ‖y + v - x‖ ≤ D)
    (period : ∀ y ∈ B, ∀ v ∈ Λ, y + v ∈ B ∧ ∃ n : ℤ,
      g (y + v) = g y + (n : ℝ) ∧ ⟪v, z⟫ = (n : ℝ) * ‖z‖ ^ 2)
    (turn : ∀ x ∈ B, ∀ y ∈ B, 1 ≤ g y - g x → r * ‖z‖ ≤ ‖y - x‖)
    (cont : ContinuousOn g B)
    (hz : 0 < ‖z‖) (hr : 0 < r) (hle : r ≤ 1) (hD : 0 < D)
    (hK : 0 ≤ K)
    (lip : ∀ u ∈ B, ∀ v ∈ B, dist (F u) (F v) ≤ K * ‖v - u‖)
    (factor : ∀ u ∈ B, ∀ v ∈ B, g u = g v → F u = F v)
    {x y : E} (hx : x ∈ B) (hy : y ∈ B) (hxy : ⟪y - x, z⟫ = 0) :
    dist (F x) (F y) ≤ K * (D * Real.sqrt (1 - r ^ 2) / r) := by
  have reps := representatives_of_periods line diam period
  have hc : ContinuousAt (fun t : ℝ => K * (D * Real.sqrt (1 - t ^ 2) / t)) r := by
    fun_prop (disch := exact hr.ne')
  apply ge_of_tendsto (hc.continuousWithinAt (s := Set.Iio r))
  filter_upwards [self_mem_nhdsWithin, mem_nhdsWithin_of_mem_nhds (Ioi_mem_nhds hr)]
    with t ht ht0
  change t < r at ht
  change 0 < t at ht0
  have small : ∀ u ∈ B, ∀ v ∈ B, ‖v - u‖ ≤ t * ‖z‖ → g v - g u ≤ 1 := by
    intro u hu v hv hdist
    by_contra! h
    exact (not_lt_of_ge (turn u hu v hv h.le)) (hdist.trans_lt (mul_lt_mul_of_pos_right ht hz))
  exact image_bound hB line reps small cont hz ht0 (ht.trans_le hle) hD hK lip factor hx hy hxy
end
end PhaseScan

#print axioms PhaseScan.step_bound
#print axioms PhaseScan.cover_bound
#print axioms PhaseScan.upper_shift
#print axioms PhaseScan.match_shift
#print axioms PhaseScan.image_bound
#print axioms PhaseScan.representatives_of_periods
#print axioms PhaseScan.transverse_rigidity
