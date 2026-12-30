import PhysicalFoldResidual
noncomputable section
open Real Filter Topology Set Matrix
namespace Wedge.Fold.Physical
open Wedge.AnalyticOptics Wedge.Terminal Wedge.Witness
set_option maxHeartbeats 1800000
set_option maxRecDepth 5000

def rescale (τ : ℝ) (w : Full) : Full := ((w.1.1*τ,w.1.2),w.2)
def unitTime : Fin 9 → ℝ := fun _ => 1

theorem rescale_analytic (t τ : ℝ) : AnalyticAt ℝ (rescale τ) (center t) :=
  (((speed_analytic t).mul (const_analytic t τ)).prod (scale_analytic t)).prod analyticAt_snd

theorem rescale_zero (t τ : ℝ) : rescale τ (center t) = center t := by
  simp [rescale,center]

theorem rescale_face (w : Full) (i : Fin 3) (τ : ℝ) :
    Record.face ((native w).rotor i) τ =
    Record.face ((native (rescale τ w)).rotor i) 1 := by
  have a : Record.angle ((native w).rotor i) τ =
      Record.angle ((native (rescale τ w)).rotor i) 1 := by
    simp only [Record.angle,native,angular,ratio,horizontal,vertical,rescale]
    ring
  rw [Record.face,Record.face,a]
  rfl

theorem rescale_residual (time : Fin 9 → ℝ) (w : Full) (i : Fin 9) :
    residual time w i = residual unitTime (rescale (time i) w) 0 := by
  have e : Record.snapshot (native w) (time i) =
      Record.snapshot (native (rescale (time i) w)) 1 := by
    rw [Record.snapshot,Record.snapshot,
      rescale_face w 0,rescale_face w 1,rescale_face w 2]
    rfl
  simp only [residual,Record.trace,Record.observations,pack,unpack_packNative,
    Pi.sub_apply,e,unitTime,base]
  simp only [rescale,mul_one]

theorem rescale_output (time : Fin 9 → ℝ) (w : Full) (i : Fin 9) (x : Coord) :
    outputLinear time w.1.1 w.1.2 x i =
      outputLinear unitTime (rescale (time i) w).1.1 (rescale (time i) w).1.2 x 0 := by
  simp [outputLinear,mulVec,dotProduct,vandermonde_apply,rescale,unitTime]

#print axioms rescale_face
#print axioms rescale_residual
#print axioms rescale_output
end Wedge.Fold.Physical
