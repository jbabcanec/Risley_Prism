import Mathlib.Topology.ContinuousMap.Bounded.Normed
import Mathlib.Analysis.Normed.Operator.Mul
import Mathlib.Tactic.FunProp

/-! The backward shift on bounded sequences has a geometric eigenvector.
The forward shift is its right inverse. -/
noncomputable section
namespace Wedge.Prepare
open Filter Topology Set
set_option maxHeartbeats 1200000
set_option maxRecDepth 4000

abbrev V := BoundedContinuousFunction ℕ ℝ
abbrev A := V →L[ℝ] V

def dropOne : A :=
  let L : V →ₗ[ℝ] V :=
    { toFun := fun x => x.compContinuous ⟨Nat.succ,continuous_of_discreteTopology⟩
      map_add' := by intros; rfl
      map_smul' := by intros; rfl }
  L.mkContinuous 1 fun x => by
    rw [one_mul]
    exact x.norm_compContinuous_le _

theorem drop_norm : ‖dropOne‖ ≤ 1 := by
  apply ContinuousLinearMap.opNorm_le_bound _ zero_le_one
  intro x
  rw [one_mul]
  exact x.norm_compContinuous_le _

def push (x : V) : V :=
  BoundedContinuousFunction.ofNormedAddCommGroup (fun n => Nat.casesOn n 0 (fun k => x k))
    continuous_of_discreteTopology ‖x‖ (by
      intro n
      cases n with
      | zero => exact (show ‖(0:ℝ)‖ ≤ ‖x‖ from by simp)
      | succ i => exact x.norm_coe_le_norm i)

def shift : A :=
  let L : V →ₗ[ℝ] V :=
    { toFun := push
      map_add' := by
        intro x y
        apply BoundedContinuousFunction.ext
        intro n
        cases n
        · exact (add_zero (0:ℝ)).symm
        · rfl
      map_smul' := by
        intro a x
        apply BoundedContinuousFunction.ext
        intro n
        cases n
        · exact (smul_zero a : a • (0:ℝ) = 0).symm
        · rfl }
  L.mkContinuous 1 fun x => by
    rw [one_mul]
    apply (BoundedContinuousFunction.norm_le (norm_nonneg _)).mpr
    intro n
    cases n with
    | zero => exact (show ‖(0:ℝ)‖ ≤ ‖x‖ from by simp)
    | succ i => exact x.norm_coe_le_norm i

theorem drop_shift (m : ℕ) : dropOne ^ m * shift ^ m = 1 := by
  have d : dropOne * shift = 1 := by ext x i; rfl
  induction m with
  | zero => simp
  | succ m ih => rw [pow_succ, pow_succ' shift, mul_assoc, ← mul_assoc dropOne, d, one_mul, ih]

def geom (t : ℝ) : V :=
  if h : ‖t‖ ≤ 1 then
    BoundedContinuousFunction.ofNormedAddCommGroup (fun n => t ^ n) continuous_of_discreteTopology
      1 (fun n => by rw [norm_pow]; exact pow_le_one₀ (norm_nonneg _) h)
  else 0

theorem geom_apply {t : ℝ} (h : ‖t‖ ≤ 1) (i : ℕ) : geom t i = t ^ i := by
  rw [geom,dif_pos h]
  rfl

theorem geom_cont : ContinuousAt geom 0 := by
  refine Metric.continuousAt_iff.mpr ?_
  intro ε e
  refine ⟨min ε 1,lt_min e zero_lt_one,?_⟩
  intro t ht
  rw [dist_zero_right,lt_min_iff] at ht
  rw [dist_eq_norm]
  apply lt_of_le_of_lt _ ht.1
  apply (BoundedContinuousFunction.norm_le (norm_nonneg _)).mpr
  intro n
  change ‖geom t n - geom 0 n‖ ≤ ‖t‖
  rw [geom_apply ht.2.le,geom_apply (by simp : ‖(0:ℝ)‖ ≤ 1)]
  cases n with
  | zero => simp
  | succ n =>
    rw [zero_pow (Nat.succ_ne_zero n),sub_zero,norm_pow,pow_succ]
    exact mul_le_of_le_one_left (norm_nonneg _) (pow_le_one₀ (norm_nonneg _) ht.2.le)

theorem eigen {t : ℝ} (h : ‖t‖ ≤ 1) (n : ℕ) : (dropOne ^ n) (geom t) = t ^ n • geom t := by
  have e : dropOne (geom t) = t • geom t := by
    apply BoundedContinuousFunction.ext
    intro k
    change geom t (k+1) = t * geom t k
    rw [geom_apply h,geom_apply h,pow_succ']
  induction n with
  | zero => simp
  | succ n ih =>
    rw [pow_succ,mul_apply_eq_comp,e,map_smul,ih,smul_smul,pow_succ' t]

theorem split_geom {t : ℝ} (h : ‖t‖ ≤ 1) (n : ℕ) :
    geom t = (∑ i : Fin n, t ^ i.val • (shift ^ i.val) (geom 0)) +
      t ^ n • (shift ^ n) (geom t) := by
  have e : geom t = geom 0 + t • shift (geom t) := by
    apply BoundedContinuousFunction.ext
    intro k
    cases k with
    | zero =>
      change geom t 0 = geom 0 0 + t * 0
      rw [geom_apply h,geom_apply (by simp : ‖(0:ℝ)‖ ≤ 1)]
      simp
    | succ k =>
      change geom t (k+1) = geom 0 (k+1) + t * geom t k
      rw [geom_apply h,geom_apply (by simp : ‖(0:ℝ)‖ ≤ 1),geom_apply h]
      simp [pow_succ']
  induction n with
  | zero => simp
  | succ n ih =>
    rw [Fin.sum_univ_castSucc,add_assoc]
    apply ih.trans
    congr 1
    change t ^ n • (shift ^ n) (geom t) =
      t ^ n • (shift ^ n) (geom 0) + t ^ (n+1) • (shift ^ (n+1)) (geom t)
    conv => lhs; rw [e, map_add, map_smul, smul_add, smul_smul]
    rw [pow_succ,pow_succ,mul_apply_eq_comp]

#print axioms drop_shift
#print axioms geom_cont
#print axioms eigen
#print axioms split_geom
end Wedge.Prepare
