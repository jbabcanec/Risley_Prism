import TangentBlock
import PairedCharts
noncomputable section
namespace Wedge.Tangent
open Wedge.Graph Wedge.NativeRank Wedge.Witness Wedge.AnalyticOptics Wedge.Terminal
open Wedge.Mixed Wedge.Angular Wedge.LastAxis Wedge.OpticalDescent
local notation "Diff" => Wedge.EulerExponents.Derivation
set_option maxHeartbeats 2000000
set_option maxRecDepth 6000
variable {K : Type} [Field K] [Algebra ℂ K] {ψ χ : ChartMap K}
open Wedge.Flow Wedge.Impact Wedge.Ordered Wedge.Spatial Wedge.Radicals

theorem Together.screen (e : Together ψ χ) (k : Fin 17) :
    (tickK ψ k).c.y = (tickK χ k).c.y := by
  have stored (i : Fin 34) : realEval ψ (fun t => output i t.val) =
      realEval χ (fun t => output i t.val) := e i
  change (evalStage ψ (fun t => (snap k t).three)).y =
    (evalStage χ (fun t => (snap k t).three)).y
  rw [evaluated_screen,evaluated_screen]
  apply Prod.ext
  · have a := stored ⟨2*k.val, by omega⟩
    simp only [output, Witness.axis, show 2*k.val / 2 = k.val by omega,
      show 2*k.val % 2 = 0 by omega] at a
    exact a
  · have a := stored ⟨2*k.val+1, by omega⟩
    simp only [output, Witness.axis, show (2*k.val+1) / 2 = k.val by omega,
      show (2*k.val+1) % 2 = 1 by omega] at a
    exact a

theorem compare [CharZero K] [IsAlgClosed K]
    (h : Specialization.Faithful ψ) (g : Specialization.Faithful χ)
    (e : Together ψ χ) (k : Fin 17) (ax : Nonempty (Axes (tickK ψ k) (tickK χ k))) :
    ∀ i : Tag, value (tickK ψ k) i = value (tickK χ k) i := by
  obtain ⟨a⟩ := ax
  exact values_eq (optical_rigidity a (physical h k) (physical g k) (e.screen k))

#print axioms Together.screen
#print axioms compare
end Wedge.Tangent
