/-
Copyright (c) 2026 Joseph Babcanec. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Joseph Babcanec
-/
import Mathlib

/-!
# Deterministic certificate: machine-checked core lemmas

The certificate logic of `risley_lattice/certify_det.py` and the paper's
Prop. (validated deterministic certificate) + Prop. (minimax hardware
floors), formalized at the level the code actually uses:

* `enclosure_bound`      : the preconditioned error identity
  `x = c - A x` with `‖A‖ < 1` pins `‖x‖ ≤ ‖c‖ / (1 - ‖A‖)`.
* `perturbed_injective`  : a map within `β < 1` of the identity has
  trivial kernel — the certified exclusion box.
* `mulVec_mono`, `fixedpoint_invariant` : entrywise-nonnegative `E`
  makes `d ↦ ν + E d` monotone, so EVERY downward iterate of the
  certificate's fixed-point loop dominates the true error.
* `midpoint_admissible`, `two_point_floor`, `minimax_floor` : if two
  parameter points produce data within `2ε` of each other, then for
  every estimator there is an admissible data realization on which its
  error is at least half their separation.  No estimator analysis, no
  distribution.
* `monotone_fixedpoint_invariant`, `monotone_iterate_bound` : the
  second-order certificate (`certify_det2.py`) iterates a NONLINEAR
  (quadratic) monotone enclosure map `Φ`; every iterate from a valid
  bound is a valid bound.
* `weighted_contraction_zero` : the box-weighted contraction test
  `max_i (Σ_k K i k r k) / r i < 1` kills the kernel of `|Δ| ≤ K|Δ|` —
  the exclusion box of the second-order certificate, in the norm
  adapted to an anisotropic box.
-/

open scoped BigOperators

section Enclosure

variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]

/-- Enclosure: if the (preconditioned) error identity `x = c - A x`
holds with `‖A‖ < 1`, the error is pinned:
`‖x‖ ≤ ‖c‖ / (1 - ‖A‖)`. -/
theorem enclosure_bound (A : E →L[ℝ] E) (hA : ‖A‖ < 1) (x c : E)
    (h : x = c - A x) : ‖x‖ ≤ ‖c‖ / (1 - ‖A‖) := by
  have hA0 : (0 : ℝ) ≤ ‖A‖ := norm_nonneg A
  have h1 : ‖x‖ ≤ ‖c‖ + ‖A‖ * ‖x‖ := by
    calc ‖x‖ = ‖c - A x‖ := by rw [← h]
      _ ≤ ‖c‖ + ‖A x‖ := norm_sub_le _ _
      _ ≤ ‖c‖ + ‖A‖ * ‖x‖ := by
          have := A.le_opNorm x
          linarith
  have h2 : (0 : ℝ) < 1 - ‖A‖ := by linarith
  rw [le_div_iff₀ h2]
  nlinarith [norm_nonneg x]

omit [NormedSpace ℝ E] in
/-- Injectivity of the preconditioned map: if `‖G y - y‖ ≤ β ‖y‖` with
`β < 1`, then `G y = 0` forces `y = 0`.  Applied with
`G = C ∘ (mean-value Jacobian)` this is the certified exclusion box:
no second explanation of the data inside it. -/
theorem perturbed_injective (G : E → E) (β : ℝ) (hβ : β < 1)
    (h : ∀ y, ‖G y - y‖ ≤ β * ‖y‖) : ∀ y, G y = 0 → y = 0 := by
  intro y hy
  by_contra hne
  have hpos : 0 < ‖y‖ := norm_pos_iff.mpr hne
  have h1 := h y
  rw [hy, zero_sub, norm_neg] at h1
  nlinarith

end Enclosure

section Componentwise

variable {n : ℕ}

/-- `mulVec` is monotone for entrywise-nonnegative matrices. -/
theorem mulVec_mono (M : Matrix (Fin n) (Fin n) ℝ)
    (hM : ∀ i j, 0 ≤ M i j) {u v : Fin n → ℝ} (huv : ∀ j, u j ≤ v j) :
    ∀ i, M.mulVec u i ≤ M.mulVec v i := by
  intro i
  simp only [Matrix.mulVec, dotProduct]
  exact Finset.sum_le_sum fun j _ =>
    mul_le_mul_of_nonneg_left (huv j) (hM i j)

/-- The invariant behind the certificate's downward iteration: if the
true (scaled, componentwise) error satisfies `δ ≤ ν + E δ` and `d`
dominates `δ`, then the next iterate `ν + E d` still dominates `δ`.
Hence every iterate of `d ↦ ν + E d` starting from any valid bound is
itself a valid bound — heuristic stopping can never produce a false
one. -/
theorem fixedpoint_invariant (M : Matrix (Fin n) (Fin n) ℝ)
    (hM : ∀ i j, 0 ≤ M i j) (ν δ d : Fin n → ℝ)
    (hδ : ∀ i, δ i ≤ ν i + M.mulVec δ i)
    (hd : ∀ i, δ i ≤ d i) :
    ∀ i, δ i ≤ ν i + M.mulVec d i := by
  intro i
  have := mulVec_mono M hM hd i
  linarith [hδ i]

end Componentwise

section TwoPoint

variable {D : Type*} [NormedAddCommGroup D] [NormedSpace ℝ D]

/-- Midpoint admissibility: if two forward images differ by at most
`2ε`, their midpoint is within `ε` of both. -/
theorem midpoint_admissible (u v : D) (ε : ℝ) (h : ‖u - v‖ ≤ 2 * ε) :
    ‖u - (2 : ℝ)⁻¹ • (u + v)‖ ≤ ε ∧ ‖v - (2 : ℝ)⁻¹ • (u + v)‖ ≤ ε := by
  have hu : u - (2 : ℝ)⁻¹ • (u + v) = (2 : ℝ)⁻¹ • (u - v) := by
    module
  have hv : v - (2 : ℝ)⁻¹ • (u + v) = -((2 : ℝ)⁻¹ • (u - v)) := by
    module
  have hn : ‖(2 : ℝ)⁻¹ • (u - v)‖ = 2⁻¹ * ‖u - v‖ := by
    rw [norm_smul]
    norm_num
  constructor
  · rw [hu, hn]; linarith
  · rw [hv, norm_neg, hn]; linarith

/-- The two-point floor: if a single data vector `y` is admissible for
BOTH parameter points `a` and `b`, then any estimator `T` errs by at
least `dist a b / 2` on one of them.  Triangle inequality; the
admissibility of `y` is what makes the bound bind (supplied by
`minimax_floor` below). -/
theorem two_point_floor {Θ Dat : Type*} [PseudoMetricSpace Θ]
    (T : Dat → Θ) (y : Dat) (a b : Θ) :
    dist a b / 2 ≤ max (dist (T y) a) (dist (T y) b) := by
  have h := dist_triangle a (T y) b
  have h1 : dist a (T y) = dist (T y) a := dist_comm _ _
  have hmax1 : dist (T y) a ≤ max (dist (T y) a) (dist (T y) b) :=
    le_max_left _ _
  have hmax2 : dist (T y) b ≤ max (dist (T y) a) (dist (T y) b) :=
    le_max_right _ _
  linarith

/-- Minimax hardware floor (paper Prop., minimax floors): if the
forward images of `a` and `b` are within `2ε` in the data norm, then
for EVERY estimator there exists an admissible data realization
(A-data at level `ε` for both truths) on which the estimator's error
is at least `dist a b / 2`.  No method — present or future — beats
this floor. -/
theorem minimax_floor {Θ : Type*} [PseudoMetricSpace Θ]
    (Φ : Θ → D) (a b : Θ) (ε : ℝ) (h : ‖Φ a - Φ b‖ ≤ 2 * ε)
    (T : D → Θ) :
    ∃ y : D, ‖Φ a - y‖ ≤ ε ∧ ‖Φ b - y‖ ≤ ε ∧
      dist a b / 2 ≤ max (dist (T y) a) (dist (T y) b) :=
  ⟨(2 : ℝ)⁻¹ • (Φ a + Φ b),
    (midpoint_admissible (Φ a) (Φ b) ε h).1,
    (midpoint_admissible (Φ a) (Φ b) ε h).2,
    two_point_floor T _ a b⟩

end TwoPoint

section SecondOrder

variable {n : ℕ}

/-- Nonlinear monotone enclosure invariant: if `Φ` is componentwise
monotone, the true (scaled, componentwise) error satisfies `δ ≤ Φ δ`, and
`d` dominates `δ`, then `Φ d` still dominates `δ`.  This is the invariant
of the second-order certificate's downward iteration of the quadratic map
`Φ(d) = ν + |E₀| d + ½ (|G|[d] + |C| H_rad[d]) d`. -/
theorem monotone_fixedpoint_invariant (Φ : (Fin n → ℝ) → (Fin n → ℝ))
    (hΦ : ∀ u v : Fin n → ℝ, (∀ j, u j ≤ v j) → ∀ i, Φ u i ≤ Φ v i)
    (δ d : Fin n → ℝ) (hδ : ∀ i, δ i ≤ Φ δ i) (hd : ∀ i, δ i ≤ d i) :
    ∀ i, δ i ≤ Φ d i :=
  fun i => le_trans (hδ i) (hΦ δ d hd i)

/-- Every iterate of a monotone enclosure map from a valid bound is a
valid bound: heuristic stopping of the iteration cannot produce a false
bound. -/
theorem monotone_iterate_bound (Φ : (Fin n → ℝ) → (Fin n → ℝ))
    (hΦ : ∀ u v : Fin n → ℝ, (∀ j, u j ≤ v j) → ∀ i, Φ u i ≤ Φ v i)
    (δ d : Fin n → ℝ) (hδ : ∀ i, δ i ≤ Φ δ i) (hd : ∀ i, δ i ≤ d i) :
    ∀ k : ℕ, ∀ i, δ i ≤ (Φ^[k] d) i := by
  intro k
  induction k with
  | zero => simpa using hd
  | succ k ih =>
    rw [Function.iterate_succ_apply']
    exact monotone_fixedpoint_invariant Φ hΦ δ _ hδ ih

/-- Weighted contraction has trivial kernel.  If `|Δ| ≤ K |Δ|`
componentwise with `K ≥ 0`, positive weights `r`, and
`Σ_k K i k * r k ≤ β * r i` for every row with `β < 1` (the code's
`beta_r < 1` test), then `Δ = 0`.  Applied to `Δ = a - b` for two
explanations of the data in the box, this is the exclusion statement of
the second-order certificate in the norm adapted to the box. -/
theorem weighted_contraction_zero (K : Matrix (Fin n) (Fin n) ℝ)
    (hK : ∀ i j, 0 ≤ K i j) (r : Fin n → ℝ) (hr : ∀ j, 0 < r j)
    (β : ℝ) (hβ : β < 1) (hrow : ∀ i, (∑ k, K i k * r k) ≤ β * r i)
    (Δ : Fin n → ℝ) (h : ∀ i, |Δ i| ≤ ∑ k, K i k * |Δ k|) :
    ∀ i, Δ i = 0 := by
  intro i
  obtain ⟨k0, -, hk0⟩ := Finset.exists_max_image Finset.univ
    (fun k => |Δ k| / r k) (Finset.univ_nonempty_iff.mpr ⟨i⟩)
  set s := |Δ k0| / r k0 with hs
  have hs0 : 0 ≤ s := div_nonneg (abs_nonneg _) (hr k0).le
  have hsk : ∀ k, |Δ k| ≤ s * r k := by
    intro k
    have hk := hk0 k (Finset.mem_univ k)
    rwa [div_le_iff₀ (hr k)] at hk
  have h1 : |Δ k0| ≤ s * (β * r k0) := by
    calc |Δ k0| ≤ ∑ k, K k0 k * |Δ k| := h k0
      _ ≤ ∑ k, K k0 k * (s * r k) := by
          apply Finset.sum_le_sum
          intro k _
          exact mul_le_mul_of_nonneg_left (hsk k) (hK k0 k)
      _ = s * ∑ k, K k0 k * r k := by
          rw [Finset.mul_sum]
          apply Finset.sum_congr rfl
          intro k _
          ring
      _ ≤ s * (β * r k0) := mul_le_mul_of_nonneg_left (hrow k0) hs0
  have h2 : s * r k0 = |Δ k0| := div_mul_cancel₀ _ (hr k0).ne'
  have h4 : s ≤ 0 := by
    by_contra hcon
    have hcon' : 0 < s := not_le.mp hcon
    have hpos : 0 < r k0 * (1 - β) := mul_pos (hr k0) (by linarith)
    have hprod := mul_pos hcon' hpos
    nlinarith [h1, h2, hprod]
  have hsz : s = 0 := le_antisymm h4 hs0
  have hi := hsk i
  rw [hsz, zero_mul] at hi
  exact abs_nonpos_iff.mp hi

end SecondOrder
