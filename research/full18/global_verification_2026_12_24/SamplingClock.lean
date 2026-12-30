import FiniteChart
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Linarith

/-! Exact clock transfer for the native vector-Snell chart.
Only the first three physical parameters (speeds) change. -/
noncomputable section
namespace Wedge.Sampling
open Wedge.AnalyticOptics
open Record

def clock (s : ℝ) (m : ℕ) (k : Fin m) : ℝ := (k.val : ℝ) / s

def scale (c : ℝ) (x : Parameters) : Parameters :=
  fun j => if j.val < 3 then c * x j else x j

theorem scale_continuous (c : ℝ) : Continuous (scale c) := by
  apply continuous_pi
  intro i
  by_cases h : i.val < 3
  · simp only [scale, if_pos h]
    exact continuous_const.mul (continuous_apply i)
  · simpa only [scale, if_neg h] using
      (continuous_apply i : Continuous (fun x : Parameters => x i))

theorem undo {s : ℝ} (hs : 0 < s) (x : Parameters) :
    scale (s / 20) (scale (20 / s) x) = x := by
  funext i
  by_cases h : i.val < 3
  · simp only [scale, if_pos h]
    field_simp
  · simp only [scale, if_neg h]

theorem undo' {s : ℝ} (hs : 0 < s) (x : Parameters) :
    scale (20 / s) (scale (s / 20) x) = x := by
  funext i
  by_cases h : i.val < 3
  · simp only [scale, if_pos h]
    field_simp
  · simp only [scale, if_neg h]

theorem rate_bound {s : ℝ} (hs : 0 < s) (v : ℝ) :
    |(20 / s) * v| ≤ 7 / 2 ↔ |v| ≤ 7 * s / 40 := by
  rw [abs_mul, abs_of_pos (show 0 < 20 / s by positivity), div_mul_eq_mul_div,
      div_le_iff₀ hs]
  constructor <;> intro h <;> linarith

theorem face_eq (s : ℝ) (x : Parameters) (j : Fin 3) (k : ℕ) :
    face ((unpack (scale (20 / s) x)).rotor j) ((k : ℝ)/20) =
    face ((unpack x).rotor j) ((k : ℝ)/s) := by
  have h0 : (Fin.castLE (by decide : 3 ≤ 18) j).val < 3 := j.isLt
  have h3 : ¬ ((Fin.castLE (by decide : 3 ≤ 18) j) + 3).val < 3 := by
    revert j
    decide
  have h6 : ¬ ((Fin.castLE (by decide : 3 ≤ 18) j) + 6).val < 3 := by
    revert j
    decide
  have alg (u p : ℝ) :
      2 * Real.pi * (20 / s * u) * ((k : ℝ)/20) + p =
      2 * Real.pi * u * ((k : ℝ)/s) + p := by ring
  simp only [face, angle, unpack, scale, if_pos h0, if_neg h3, if_neg h6, alg]

theorem snap_eq (s : ℝ) (x : Parameters) (k : ℕ) :
    snapshot (unpack (scale (20 / s) x)) ((k : ℝ)/20) =
    snapshot (unpack x) ((k : ℝ)/s) := by
  simp only [snapshot, face_eq]
  rfl

theorem trace_eq (s : ℝ) (x : Parameters) (m : ℕ) :
    trace (clock20 m) (scale (20 / s) x) = trace (clock s m) x := by
  funext i
  simp only [trace, observations, clock20, clock, snap_eq]

theorem domain_eq (s : ℝ) (x : Parameters) (m : ℕ) :
    scale (20 / s) x ∈ domain (clock20 m) ↔ x ∈ domain (clock s m) := by
  have ch : Chart (unpack (scale (20 / s) x)) ↔ Chart (unpack x) := by
    constructor
    · intro h
      refine ⟨?_, h.ax, h.ay⟩
      intro i
      have hi : ¬ ((Fin.castLE (by decide : 3 ≤ 18) i) + 3).val < 3 := by
        revert i
        decide
      simpa only [unpack, scale, if_neg hi] using h.wedge i
    · intro h
      refine ⟨?_, h.ax, h.ay⟩
      intro i
      have hi : ¬ ((Fin.castLE (by decide : 3 ≤ 18) i) + 3).val < 3 := by
        revert i
        decide
      simpa only [unpack, scale, if_neg hi] using h.wedge i
  constructor
  · intro h
    refine ⟨ch.mp h.chart, fun i => ?_⟩
    simpa only [clock20, clock, snap_eq] using h.strict i
  · intro h
    refine ⟨ch.mpr h.chart, fun i => ?_⟩
    simpa only [clock20, clock, snap_eq] using h.strict i

theorem flat_face (a : Rotor) (h : a.wedge = 0) (t u : ℝ) :
    face a t = face a u := by simp [face, h]

/-- The alias condition cannot be imposed on a flat face. -/
theorem flat_any_rate (a b : Rotor) (ha : a.wedge = 0) (hb : b.wedge = 0)
    (t : ℝ) : face a t = face b t := by simp [face, ha, hb]

/-- A uniqueness conclusion on the reference grid, if obtained, transfers
to any frequency with no additional restrictions on the competitor set. -/
theorem transfer_fiber {s : ℝ} (hs : 0 < s) (m : ℕ)
    (S : Set Parameters) (x : Parameters)
    (h : ∀ z ∈ scale (20 / s) '' S,
      trace (clock20 m) z = trace (clock20 m) (scale (20 / s) x) →
      z = scale (20 / s) x) :
    ∀ y ∈ S, trace (clock s m) y = trace (clock s m) x → y = x := by
  intro y hy he
  have e := h (scale (20 / s) y) ⟨y,hy,rfl⟩ (by rw [trace_eq, trace_eq,he])
  simpa only [undo hs] using congrArg (scale (s / 20)) e

#print axioms flat_any_rate
#print axioms transfer_fiber
#print axioms scale_continuous
#print axioms undo
#print axioms undo'
#print axioms rate_bound
#print axioms face_eq
#print axioms snap_eq
#print axioms trace_eq
#print axioms domain_eq
#print axioms flat_face
end Wedge.Sampling

