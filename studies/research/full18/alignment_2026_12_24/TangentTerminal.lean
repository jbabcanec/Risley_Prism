import TangentUnit
import TangentProjection
import TangentGlass
noncomputable section
namespace Wedge.Tangent
open Wedge.Graph Wedge.NativeRank Wedge.Witness Wedge.AnalyticOptics Wedge.Terminal
open Wedge.Mixed Wedge.Angular Wedge.LastAxis Wedge.OpticalDescent
local notation "Diff" => Wedge.EulerExponents.Derivation
set_option maxHeartbeats 2000000
set_option maxRecDepth 6000
variable {K : Type} [Field K] [Algebra ℂ K] {ψ χ : ChartMap K}
open Wedge.Flow Wedge.Impact Wedge.Ordered Wedge.Spatial Wedge.Radicals

theorem Frame.earlier (b : Frame ψ) (k : Fin 17) (j : Fin 18)
    (n : j = 5 ∨ j = 11) :
    Earlier (constantsOf (b.D j)) (tickK ψ k) (unit ψ k) := by
  have a := b.hold_face k 0 j (by rcases n with rfl|rfl <;> decide)
    (by rcases n with rfl|rfl <;> decide) (by rcases n with rfl|rfl <;> decide)
  have c := b.hold_face k 1 j (by rcases n with rfl|rfl <;> decide)
    (by rcases n with rfl|rfl <;> decide) (by rcases n with rfl|rfl <;> decide)
  have z := b.beam_fixed k j n
  have w := b.unit_fixed k j n
  exact ⟨z.1,z.2,b.hold_index k 0 j (by rcases n with rfl|rfl <;> decide),
    b.hold_index k 1 j (by rcases n with rfl|rfl <;> decide),a.1,a.2,c.1,c.2,w.1,w.2⟩

theorem terminal_data [CharZero K] [IsAlgClosed K]
    (b : Frame ψ) (h : Specialization.Faithful ψ) (k : Fin 17)
    (rx : PhysicalTick (tickK ψ k))
    (mid : dot (tickK ψ k).b.u (tickK ψ k).b.u ≠ 1) :
    UpperData (tickK ψ k) := by
  have nz : mag ψ ≠ 0 := by
    intro z
    apply rx.gc.u2
    rw [factor_face,z]
    simp [scale,dot]
  obtain ⟨r,t,d⟩ := angular_projection b k rx
  exact ⟨mid,r,t,d,mag ψ,unit ψ k,constantsOf (b.D 11),constantsOf (b.D 5),nz,unit_dot ψ k,
    factor_face ψ k,constant_closed _,b.earlier k 11 (.inr rfl),b.mag_fixed,
    b.glass_moves k h rx,constant_closed _,b.earlier k 5 (.inl rfl),
    b.hold_index k 2 5 (by decide),b.mag_moves h nz⟩

#print axioms Frame.earlier
#print axioms terminal_data
end Wedge.Tangent
