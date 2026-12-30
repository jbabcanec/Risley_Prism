import SeriesShift
import Mathlib.Analysis.Normed.Operator.CompleteCodomain
import Mathlib.Analysis.Analytic.Constructions

/-! Give the bounded sequences their normed space structure explicitly
so that all operator constructions use the same module instance. -/
noncomputable section
namespace Wedge.Prepare
open Filter Topology Set
set_option maxHeartbeats 1200000
set_option maxRecDepth 4000

def X := V
instance : NormedAddCommGroup X := inferInstanceAs (NormedAddCommGroup V)
instance : NormedSpace ℝ X := inferInstanceAs (NormedSpace ℝ V)
instance : CompleteSpace X := inferInstanceAs (CompleteSpace V)


abbrev Alg := X →L[ℝ] X
def D : Alg := dropOne
def R : Alg := shift
def v : ℝ → X := geom
def zeroRead : X →L[ℝ] ℝ := BoundedContinuousFunction.evalCLM ℝ 0

theorem D_bound : ‖D‖ ≤ 1 := drop_norm

theorem DR (n : ℕ) : D ^ n * R ^ n = 1 := drop_shift n

theorem v_cont : ContinuousAt v 0 := geom_cont

theorem read_v {s : ℝ} (h : ‖s‖ ≤ 1) : zeroRead (v s) = 1 := by
  change geom s 0 = 1
  rw [geom_apply h, pow_zero]

instance : Nontrivial X := by
  refine ⟨v 0, 0, fun eq => ?_⟩
  have h := read_v (show ‖(0:ℝ)‖ ≤ 1 by simp)
  rw [eq,map_zero] at h
  exact zero_ne_one h

theorem v_eigen {t : ℝ} (ht : ‖t‖ ≤ 1) (k : ℕ) : (D ^ k) (v t) = t ^ k • v t :=
  eigen ht k

theorem split_v {t : ℝ} (ht : ‖t‖ ≤ 1) (k : ℕ) :
    v t = (∑ i : Fin k, t ^ i.val • (R ^ i.val) (v 0)) + t ^ k • (R ^ k) (v t) :=
  split_geom ht k

#print axioms DR
#print axioms split_v
#print axioms v_eigen
end Wedge.Prepare
