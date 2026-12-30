import CoeffAnalytic
import PhysicalFoldQuadratic
noncomputable section
open Filter Topology Matrix
namespace Wedge.Fold.Physical
set_option maxHeartbeats 2200000
set_option maxRecDepth 6000

def predictedLinear (t : ℝ) (i : Idx) (x : Coord) : ℝ :=
  ∑ j : Fin 11, value t (lift (linear i j)) * x (Fin.castLE (by decide : 11 ≤ 18) j)

def coeffVelocity (t : ℝ) (v : Coord) (k : Fin 12) : ℝ :=
  ∑ j : Fin 7, value t (dCoeff k j) * v ⟨11+j.val,by omega⟩

def rayCoeff (t : ℝ) (v : Coord) (k : Fin 12) (r : ℝ) :=
  coeff (point t + r • v) k

theorem raw_apply (t : ℝ) (v : Coord) (i : Idx) :
    (raw t).mulVec v i =
    predictedLinear t i v + ∑ k : Fin 12, value t (lift (weight i k)) * coeffVelocity t v k := by
  change (∑ j : Fin (11+7), raw t i j * v j) = _
  rw [Fin.sum_univ_add]
  congr 1
  · unfold coeffVelocity
    simp only [raw,Matrix.of_apply,Fin.val_natAdd,
      show ∀ j : Fin 7, ¬11 + j.val < 11 from fun j => by omega,
      if_false,Nat.add_sub_cancel_left,Finset.sum_mul,Finset.mul_sum]
    rw [Finset.sum_comm]
    apply Finset.sum_congr rfl
    intro k _
    apply Finset.sum_congr rfl
    intro j _
    rw [mul_assoc]
    rfl

theorem linear_derivative (t : ℝ) (v : Coord) (i : Idx) (s : ℝ) :
    HasDerivAt (fun r => predictedLinear t i (point t + r • v))
      (predictedLinear t i v) s := by
  unfold predictedLinear
  refine HasDerivAt.fun_sum ?_
  intro j _
  apply HasDerivAt.const_mul
  let l := Fin.castLE (by decide : 11 ≤ 18) j
  change HasDerivAt (fun r => point t l + r * v l) (v l) s
  simpa using (hasDerivAt_const s (point t l)).fun_add ((hasDerivAt_id' s).mul_const (v l))

theorem rows_derivative (t : ℝ) (v : Coord) (i : Idx) {s : ℝ} {u : Fin 12 → ℝ}
    (h : ∀ k, HasDerivAt (rayCoeff t v k) (u k) s) :
    HasDerivAt (fun r : ℝ => prediction t (point t + r • v) i)
      (predictedLinear t i v + ∑ k : Fin 12, value t (lift (weight i k)) * u k) s := by
  let w := fun k : Fin 12 => value t (lift (weight i k))
  have d : HasDerivAt (fun r => ∑ k, w k * rayCoeff t v k r)
      (∑ k, w k * u k) s := by
    exact HasDerivAt.fun_sum (fun k _ => (h k).const_mul (w k))
  exact (linear_derivative t v i s).fun_add d

theorem prediction_first (t : ℝ) (v : Coord) (i : Idx)
    (h : ∀ k, HasDerivAt (rayCoeff t v k) (coeffVelocity t v k) 0) :
    HasDerivAt (fun r : ℝ => prediction t (point t + r • v) i) ((raw t).mulVec v i) 0 := by
  rw [raw_apply]
  exact rows_derivative t v i h

theorem coeff_smooth (t : ℝ) (v : Coord) :
    ∀ᶠ r in 𝓝 (0:ℝ), ∀ k, DifferentiableAt ℝ (rayCoeff t v k) r := by
  apply Filter.eventually_all.mpr
  intro k
  have c : AnalyticAt ℝ (fun r : ℝ => point t + r • v) 0 :=
    analyticAt_const.add (analyticAt_id.smul analyticAt_const)
  have h : AnalyticAt ℝ (fun x => coeff x k) (point t + (0:ℝ) • v) := by
    rw [zero_smul,add_zero]
    exact coeff_analytic t k
  exact ((h.comp (f := fun r : ℝ => point t + r • v) c).eventually_analyticAt).mono (fun r hr => hr.differentiableAt)

theorem prediction_second (t : ℝ) (i : Idx)
    (h : ∀ k, HasDerivAt (deriv (rayCoeff t (right t) k)) (value t (ddCoeff R k)) 0) :
    HasDerivAt (deriv (fun r : ℝ => prediction t (point t + r • right t) i))
      (secondVector t i) 0 := by
  let w := fun k : Fin 12 => value t (lift (weight i k))
  have d : HasDerivAt (fun r => ∑ k, w k * deriv (rayCoeff t (right t) k) r)
      (secondVector t i) 0 := by
    exact HasDerivAt.fun_sum (fun k _ => (h k).const_mul (w k))
  have a := (hasDerivAt_const (0:ℝ) (predictedLinear t i (right t))).fun_add d
  rw [zero_add] at a
  apply a.congr_of_eventuallyEq
  filter_upwards [coeff_smooth t (right t)] with s hs
  exact (rows_derivative t (right t) i (fun k => (hs k).hasDerivAt)).deriv

#print axioms raw_apply
#print axioms prediction_first
#print axioms prediction_second
end Wedge.Fold.Physical
