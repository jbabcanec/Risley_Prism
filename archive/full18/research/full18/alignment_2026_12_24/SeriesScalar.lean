import SeriesColumns
import SeriesArithmetic
noncomputable section
open Filter Topology Real
namespace Wedge.Fold.Physical.SeriesCheck
open Wedge.AnalyticOptics Wedge.Minor
set_option maxHeartbeats 3000000
set_option maxRecDepth 6000

def side (x : Coord) (p : ℝ → Fin 11 → ℝ) (w : ℝ → Fin 12 → ℝ) (z : ℝ) :=
  plain p x z - ∑ i, coeff x i * w z i

theorem side_series (t : ℝ) (x : Coord) (p : ℝ → Fin 11 → ℝ) (w : ℝ → Fin 12 → ℝ)
    (ap : ∀ j, AnalyticAt ℝ (fun z => p z j) 0)
    (aw : ∀ i, AnalyticAt ℝ (fun z => w z i) 0) (row : ℕ → ℕ)
    (lp : ∀ k, k < 9 → ∀ j, term (fun z => p z j) k = rat (linear (row k) j.val))
    (lw : ∀ k, k < 9 → ∀ i, -term (fun z => w z i) k = rat (weight (row k) i.val)) :
    ∃ R : ℝ → ℝ, ContinuousAt R 0 ∧ ∀ᶠ z in 𝓝 (0:ℝ),
      side x p w z = (∑ i ∈ Finset.range 9, z^i * prediction t x (row i)) + z^9 * R z := by
  let P (j : Fin 11) (z : ℝ) := x (Fin.castLE (by decide : 11 ≤ 18) j) * p z j
  let W (i : Fin 12) (z : ℝ) := coeff x i * w z i
  have a (j : Fin 11) : AnalyticAt ℝ (P j) 0 := analyticAt_const.mul (ap j)
  have b (i : Fin 12) : AnalyticAt ℝ (W i) 0 := analyticAt_const.mul (aw i)
  have h : AnalyticAt ℝ (side x p w) 0 := (finite_analytic a).sub (finite_analytic b)
  have eq (k : ℕ) (hk : k < 9) : term (side x p w) k = prediction t x (row k) := by
    change term (fun z => (∑ j, P j z) - ∑ i, W i z) k = _
    rw [minus _ (finite_analytic a) (finite_analytic b),add_terms _ a,add_terms _ b,
      sub_eq_add_neg,← Finset.sum_neg_distrib]
    unfold prediction
    congr 1
    · apply Finset.sum_congr rfl
      intro i _
      unfold P
      rw [times _ (ap i),lp k hk,evaluate,mul_comm]
    · apply Finset.sum_congr rfl
      intro i _
      unfold W
      rw [times _ (aw i),evaluate,← lw k hk]
      ring
  obtain ⟨R,c,r⟩ := expansion h 9
  refine ⟨R,c,?_⟩
  filter_upwards [r] with z hz
  rw [hz]
  exact congrArg (· + z^9 * R z) (Finset.sum_congr rfl fun i hi =>
    congrArg (z^i * ·) (eq i (Finset.mem_range.mp hi)))

#print axioms side_series
end Wedge.Fold.Physical.SeriesCheck
