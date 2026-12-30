import SeriesSpace
import Mathlib.Analysis.Analytic.Constructions
import Mathlib.Analysis.Normed.Operator.CompleteCodomain
import Mathlib.Analysis.Analytic.ChangeOrigin
import Mathlib.Tactic.Positivity

/-! Replace the final scalar variable in each homogeneous term by the
backward shift. Expanding by multilinearity costs a factor of at most
two per input, preserving a positive radius of convergence. -/
noncomputable section
namespace Wedge.Prepare
open Filter Topology Set
open scoped ENNReal NNReal
set_option maxHeartbeats 1200000
set_option maxRecDepth 4000
variable {E : Type} [NormedAddCommGroup E] [NormedSpace ℝ E]

variable {n : ℕ}

def horizontal : (E × ℝ) →L[ℝ] (E × ℝ) :=
  (ContinuousLinearMap.inl ℝ E ℝ).comp (ContinuousLinearMap.fst ℝ E ℝ)

def vertical : (E × ℝ) →L[ℝ] (E × ℝ) :=
  (ContinuousLinearMap.inr ℝ E ℝ).comp (ContinuousLinearMap.snd ℝ E ℝ)

def slots (s : Finset (Fin n)) (i : Fin n) : (E × ℝ) →L[ℝ] (E × ℝ) :=
  if i ∈ s then vertical else horizontal

def scale (k : ℕ) : ℝ →L[ℝ] Alg :=
  (ContinuousLinearMap.id ℝ ℝ).smulRight (D ^ k)

theorem scale_bound (k : ℕ) : ‖scale k‖ ≤ 1 := by
  apply ContinuousLinearMap.opNorm_le_bound _ zero_le_one
  intro x
  change ‖x • (D ^ k)‖ ≤ 1 * ‖x‖
  rw [norm_smul,one_mul]
  exact mul_le_of_le_one_right (norm_nonneg _)
    ((norm_pow_le D k).trans (pow_le_one₀ (norm_nonneg _) D_bound))

theorem slots_bound (s : Finset (Fin n)) (i : Fin n) :
    ‖slots (E:=E) s i‖ ≤ 1 := by
  apply ContinuousLinearMap.opNorm_le_bound _ zero_le_one
  intro x
  rw [one_mul,slots]
  split
  · change ‖((0:E),x.2)‖ ≤ ‖x‖
    simp [Prod.norm_def]
  · change ‖(x.1,(0:ℝ))‖ ≤ ‖x‖
    simp [Prod.norm_def]

def liftSeries (p : FormalMultilinearSeries ℝ (E × ℝ) ℝ) :
    FormalMultilinearSeries ℝ (E × ℝ) Alg :=
  fun n => ∑ s : Finset (Fin n),
    (scale s.card).compContinuousMultilinearMap ((p n).compContinuousLinearMap (slots s))

theorem lift_bound (p : FormalMultilinearSeries ℝ (E × ℝ) ℝ) (n : ℕ) :
    ‖liftSeries p n‖ ≤ 2^n * ‖p n‖ := by
  unfold liftSeries
  refine le_trans (norm_sum_le Finset.univ (fun s : Finset (Fin n) =>
    (scale s.card).compContinuousMultilinearMap ((p n).compContinuousLinearMap (slots s)))) ?_
  have eq : 2^n * ‖p n‖ = ∑ _s : Finset (Fin n), ‖p n‖ := by
    simp [Finset.sum_const, nsmul_eq_mul,Fintype.card_finset]
  rw [eq]
  apply Finset.sum_le_sum
  intro s _
  refine le_trans ((scale s.card).norm_compContinuousMultilinearMap_le
    ((p n).compContinuousLinearMap (slots s))) ?_
  apply (mul_le_of_le_one_left (norm_nonneg _) (scale_bound s.card)).trans
  apply ((p n).norm_compContinuousLinearMap_le (slots s)).trans
  apply mul_le_of_le_one_right (norm_nonneg _)
  exact Finset.prod_le_one (fun i _ => norm_nonneg _) (fun i _ => slots_bound s i)

theorem lift_radius (p : FormalMultilinearSeries ℝ (E × ℝ) ℝ) (hp : 0 < p.radius) :
    0 < (liftSeries p).radius := by
  obtain ⟨r,hr,hl⟩ := ENNReal.lt_iff_exists_nnreal_btwn.mp hp
  have rp : 0 < r := by exact_mod_cast hr
  obtain ⟨C,_,b⟩ := p.norm_mul_pow_le_of_lt_radius hl
  have pos : 0 < r / 2 := by positivity
  refine lt_of_lt_of_le (show (0:ENNReal) < ↑(r / 2 : ℝ≥0) by exact_mod_cast pos)
    ((liftSeries p).le_radius_of_bound C ?_)
  intro n
  apply (mul_le_mul_of_nonneg_right (lift_bound p n) (by positivity : 0 ≤ ((↑(r / 2 : ℝ≥0) : ℝ) ^ n))).trans
  rw [mul_comm (2^n : ℝ),mul_assoc,← mul_pow]
  push_cast
  rw [mul_comm (2:ℝ),div_mul_cancel₀ _ two_ne_zero]
  exact b n

#print axioms lift_bound
#print axioms lift_radius
end Wedge.Prepare
