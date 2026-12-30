import SpecNative
import GraphPoint

/-! The same generic evaluation handles physical graph polynomials and
analytic readout invariants. No change of generic point is required. -/
noncomputable section
namespace Wedge.Specialization
open Wedge.Witness Wedge.AnalyticOptics MvPolynomial

theorem chart_analytic (i : Slot) :
    AnalyticOnNhd ℝ (fun x => physicalGraph x i) allowed := by
  intro x hx
  have coords := (analyticAt_pi_iff (f := fun (j : Fin 18) (x : Record.Parameters) => x j)
    (e:=x) (𝕜:=ℝ)).mp analyticAt_id
  have cast {f : Record.Parameters → ℝ} (d : AnalyticAt ℝ f x) :
      AnalyticAt ℝ (fun y => (f y : ℂ)) x :=
    (Complex.ofRealCLM.analyticAt (f x)).comp (f:=f) d
  cases i with
  | linear j => exact cast (coords (linearIndex j))
  | spot j => exact output_analytic j x hx.1
  | turn j b =>
    have d : AnalyticAt ℝ (turnAngle j) x := analyticAt_const.mul (coords (turnIndex j))
    cases b
    · exact cast (Real.analyticAt_cos.comp (f:=turnAngle j) d)
    · exact cast (Real.analyticAt_sin.comp (f:=turnAngle j) d)

theorem graph_support {K : Type} [Field K] [Algebra ℂ K]
    {ψ : (allowed → ℂ) →ₐ[ℂ] K} (h : Faithful ψ) : Graph.Faithful ψ := by
  intro p
  change aeval (image ψ physicalGraph) p = 0 ↔ p ∈ relations physicalGraph
  rw [← image_eval]
  constructor
  · exact h _ (analytic_eval chart_analytic p)
  · intro hp
    have vanish : restrict allowed (atRecord physicalGraph p) = 0 := by
      funext x
      exact hp x.val x.property
    rw [vanish, map_zero]

#print axioms chart_analytic
#print axioms graph_support
end Wedge.Specialization
end
