import TangentTerminal
import TangentScreen
import PairedFresh
import MixedResolve
import PairedDescent

/-! Comparison of the two ordered optical stacks over the full
observed field. The second description need not be close to the first.
The optical and differential hypotheses are derived for both charts. -/
noncomputable section
namespace Wedge.Tangent
open Wedge.Graph Wedge.NativeRank Wedge.Witness Wedge.AnalyticOptics Wedge.Terminal
open Wedge.Mixed Wedge.Angular Wedge.LastAxis Wedge.OpticalDescent
local notation "Diff" => Wedge.EulerExponents.Derivation
set_option maxHeartbeats 2000000
set_option maxRecDepth 6000
variable {K : Type} [Field K] [Algebra ℂ K] {ψ χ : ChartMap K}
open Wedge.Flow Wedge.Impact Wedge.Ordered Wedge.Spatial Wedge.Radicals

theorem aligned [CharZero K] [IsAlgClosed K]
    (h : Specialization.Faithful ψ) (g : Specialization.Faithful χ)
    (e : Together ψ χ) (k : Fin 17) :
    Nonempty (Axes (tickK ψ k) (tickK χ k)) := by
  obtain ⟨b⟩ := frame h
  obtain ⟨c⟩ := frame g
  exact Mixed.resolved isq (physical h k) (physical g k) (e.screen k)
    (axis b) (block b c h g e k) (Paired.fresh g k)
    (terminal_data c g k (physical g k) (Paired.middle_ne g k))

theorem comparison : Paired.Comparison := by
  intro K _ _ _ _ ψ χ h g e k _ i
  exact compare h g e k (aligned h g e k) i

theorem identification : GlobalReduction.GenericIdentification :=
  Paired.identification comparison

#print axioms aligned
#print axioms comparison
#print axioms identification
end Wedge.Tangent
