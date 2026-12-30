import GraphFinite
import Descent

/-! The actual three-stage ray on the seventeen clock ticks, evaluated at
the generic point of the chart. -/
noncomputable section
namespace Wedge.Graph
open Wedge.AnalyticOptics Wedge.LastAxis Wedge.OpticalDescent
variable {K : Type} [Field K] [Algebra ℂ K]

def snap (k : Fin 17) (t : ChartPt) :=
  Record.snapshot (Record.unpack t.val) (Record.clock20 17 k)

def evalStage (ψ : (ChartPt → ℂ) →ₐ[ℂ] K) (s : ChartPt → StageInput) : Stage K :=
  let v := realEval ψ
  ⟨(v (fun t => (s t).p.1),v (fun t => (s t).p.2)),
    (v (fun t => (s t).q.1),v (fun t => (s t).q.2)),
    (v (fun t => (s t).u.1),v (fun t => (s t).u.2)),
    v (fun t => (s t).H),v (fun t => (s t).Z),
    v (fun t => (s t).ell),v (fun t => (s t).t)⟩

def tickK (ψ : (ChartPt → ℂ) →ₐ[ℂ] K) (k : Fin 17) : Tick K :=
  ⟨evalStage ψ (fun t => (snap k t).one),
   evalStage ψ (fun t => (snap k t).two),
   evalStage ψ (fun t => (snap k t).three)⟩

theorem evalSlope (ψ : (ChartPt → ℂ) →ₐ[ℂ] K) (s : ChartPt → StageInput) :
    (evalStage ψ s).r =
      (realEval ψ (fun t => (s t).r.1),realEval ψ (fun t => (s t).r.2)) := by
  have div (x y : ChartPt → ℝ) : realEval ψ (fun t => x t / y t) = realEval ψ x / realEval ψ y := by
    change realEval ψ (x / y) = _
    rw [div_eq_mul_inv,map_mul,evalInv,div_eq_mul_inv]
  exact Prod.ext (div (fun t => (s t).q.1) (fun t => (s t).H)).symm
    (div (fun t => (s t).q.2) (fun t => (s t).H)).symm

#print axioms evalSlope
end Wedge.Graph
end

