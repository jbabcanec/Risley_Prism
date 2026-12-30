import Mathlib.Analysis.Calculus.FDeriv.Analytic
import Mathlib.Analysis.Normed.Module.Multilinear.Curry
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Positivity

/-! A divided difference with analytic dependence on all the coordinates.
Each multilinear coefficient telescopes one slot at a time. -/
noncomputable section
open Filter Topology
namespace Wedge.Hadamard
set_option maxHeartbeats 1200000

variable {E F : Type} [NormedAddCommGroup E] [NormedSpace ℝ E]
  [NormedAddCommGroup F] [NormedSpace ℝ F]
  {n : ℕ}

def slot (A : E →L[ℝ] E) (i : Fin (n+1)) (j : Fin n) : E →L[ℝ] E :=
  if (i.succAbove j).val < i.val then ContinuousLinearMap.id ℝ E else A

def step (A : E →L[ℝ] E) (x : E) (k : ℕ) (j : Fin (n+1)) : E :=
  if j.val < k then x else A x

theorem insert_next (A : E →L[ℝ] E) (x : E) (i : Fin (n+1)) :
    Fin.insertNth (α := fun _ => E) i x (fun j => slot A i j x) =
      step A x (i.val + 1) := by
  funext k
  refine i.succAboveCases ?_ (fun j => ?_) k
  · rw [Fin.insertNth_apply_same]
    simp [step]
  · rw [Fin.insertNth_apply_succAbove]
    have ne := i.succAbove_ne j
    unfold slot step
    split_ifs <;> first | rfl | omega

theorem insert_prev (A : E →L[ℝ] E) (x : E) (i : Fin (n+1)) :
    Fin.insertNth (α := fun _ => E) i (A x) (fun j => slot A i j x) =
      step A x i.val := by
  funext k
  refine i.succAboveCases ?_ (fun j => ?_) k
  · rw [Fin.insertNth_apply_same]
    simp [step]
  · rw [Fin.insertNth_apply_succAbove]
    unfold slot step
    split_ifs <;> rfl

def divided (A : E →L[ℝ] E) (v : E) (P : FormalMultilinearSeries ℝ E F) :
    FormalMultilinearSeries ℝ E F := fun k =>
  ∑ i : Fin (k+1), (((P (k+1)).curryMid i) v).compContinuousLinearMap (slot A i)

theorem telescope (A : E →L[ℝ] E) (v : E) (P : FormalMultilinearSeries ℝ E F)
    (x : E) (r : ℝ) (eq : x - A x = r • v) (k : ℕ) :
    r • divided A v P k (fun _ => x) =
      P (k+1) (fun _ => x) - P (k+1) (fun _ => A x) := by
  let H := fun j : ℕ => P (k+1) (step A x j)
  have diff (i : Fin (k+1)) : r • (((P (k+1)).curryMid i) v)
      (fun j => slot A i j x) = H (i.val+1) - H i.val := by
    unfold H
    rw [← insert_next A x i,← insert_prev A x i,← ContinuousMultilinearMap.curryMid_apply,
      ← ContinuousMultilinearMap.curryMid_apply,← sub_apply,
      ← map_sub,eq,map_smul]
    rfl
  have last : step (n := k) A x (k+1) = fun _ => x := by
    funext i
    exact if_pos i.isLt
  have first : step (n := k) A x 0 = fun _ => A x := by funext i; simp [step]
  simp only [divided,sum_apply,
    ContinuousMultilinearMap.compContinuousLinearMap_apply,Finset.smul_sum,diff]
  rw [Fin.sum_univ_eq_sum_range (fun j => H (j+1) - H j),Finset.sum_range_sub]
  unfold H
  rw [last,first]

theorem divided_norm (A : E →L[ℝ] E) (a : ‖A‖ ≤ 1) (v : E)
    (P : FormalMultilinearSeries ℝ E F) (k : ℕ) :
    ‖divided A v P k‖ ≤ (k+1:ℝ) * (‖P (k+1)‖ * ‖v‖) := by
  have b (i : Fin (k+1)) : ∏ j : Fin k, ‖slot A i j‖ ≤ 1 := by
    refine Finset.prod_le_one (fun _ _ => norm_nonneg _) ?_
    intro j _
    unfold slot
    split_ifs
    · exact ContinuousLinearMap.opNorm_le_bound _ zero_le_one (by intro x; simp)
    · exact a
  unfold divided
  refine (norm_sum_le _ _).trans ?_
  apply le_trans (b := ∑ _i : Fin (k+1), ‖P (k+1)‖ * ‖v‖)
  · apply Finset.sum_le_sum
    intro i _
    refine (ContinuousMultilinearMap.norm_compContinuousLinearMap_le _ _).trans ?_
    refine (mul_le_of_le_one_right (norm_nonneg _) (b i)).trans ?_
    simpa only [ContinuousMultilinearMap.norm_curryMid] using
      ((P (k+1)).curryMid i).le_opNorm v
  · simp

#print axioms telescope
#print axioms divided_norm
end Wedge.Hadamard
