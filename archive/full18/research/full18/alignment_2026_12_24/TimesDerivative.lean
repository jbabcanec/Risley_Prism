import TimesChart
import ArbitraryRank

/-! Analyticity of the derivative in the scanner variables, with the
timestamps themselves varying. -/
noncomputable section
namespace Wedge.Arbitrary
open Set Wedge.AnalyticOptics Wedge.AnalyticOptics.Record Wedge.Fold
set_option maxHeartbeats 1800000
set_option maxRecDepth 4000

def jointFlat := coord ∘ jointTrace

theorem joint_analytic : AnalyticOnNhd ℝ jointFlat jointDomain :=
  fun p hp => (coord.toContinuousLinearMap.analyticAt _).comp (joint_chart p hp).1

theorem partial_derivative (p : Joint) (hp : p ∈ jointDomain) (v : Parameters) :
    fderiv ℝ (flattened p.1) p.2 v = fderiv ℝ jointFlat p (0,v) := by
  have h : HasFDerivAt (fun x : Parameters => (p.1,x))
      (ContinuousLinearMap.inr ℝ Times Parameters) p.2 :=
    hasFDerivAt_prodMk_right p.1 p.2
  have e : fderiv ℝ (flattened p.1) p.2 = (fderiv ℝ jointFlat p).comp
      (ContinuousLinearMap.inr ℝ Times Parameters) :=
    (show HasFDerivAt (jointFlat ∘ (fun x => (p.1,x)))
      ((fderiv ℝ jointFlat p).comp (ContinuousLinearMap.inr ℝ Times Parameters)) p.2 from
      HasFDerivAt.comp (g := jointFlat) p.2
        (joint_analytic p hp).differentiableAt.hasFDerivAt h).fderiv
  rw [e]
  rfl

def partialJac (p : Joint) : Matrix (Fin 18) (Fin 18) ℝ :=
  Matrix.of fun i j => fderiv ℝ jointFlat p (0,Pi.single j 1) i

theorem partial_analytic (i j : Fin 18) :
    AnalyticOnNhd ℝ (fun p => partialJac p i j) jointDomain := by
  intro p hp
  let ev := ContinuousLinearMap.apply ℝ Parameters ((0,Pi.single j 1) : Joint)
  have a : AnalyticAt ℝ (fun q => fderiv ℝ jointFlat q (0,Pi.single j 1)) p :=
    (ev.analyticAt _).comp (joint_analytic p hp).fderiv
  exact (analyticAt_pi_iff (f := fun k q => fderiv ℝ jointFlat q (0,Pi.single j 1) k)).mp a i

theorem partial_regular {p : Joint} (hp : p ∈ jointDomain) :
    Function.Injective (partialJac p).mulVec ↔
      Function.Injective (fderiv ℝ (trace p.1) p.2) := by
  have eq : partialJac p = jac (flattened p.1) p.2 := by
    ext i j
    simp only [jac,LinearMap.toMatrix'_apply,ContinuousLinearMap.coe_coe,
      partial_derivative p hp,partialJac,Matrix.of_apply]
  rw [eq,jac_mulVec]
  exact flat_regular hp.1

#print axioms partial_derivative
#print axioms partial_analytic
#print axioms partial_regular
end Wedge.Arbitrary
