import TangentStatic
import TangentRaw
noncomputable section
namespace Wedge.Tangent
open Wedge.Graph Wedge.NativeRank Wedge.Witness Wedge.AnalyticOptics Wedge.Terminal
open Wedge.Mixed Wedge.Angular Wedge.LastAxis Wedge.OpticalDescent
local notation "Diff" => Wedge.EulerExponents.Derivation
set_option maxHeartbeats 2000000
set_option maxRecDepth 6000
variable {K : Type} [Field K] [Algebra ℂ K] {ψ χ : ChartMap K}
open Wedge.Flow Wedge.Impact Wedge.Ordered Wedge.Spatial Wedge.Radicals

def mag (ψ : ChartMap K) := realEval ψ (fun x => Real.tan (x.val 5))
def theta (k : Fin 17) (x : Params) :=
  Record.angle ((Record.unpack x).rotor 2) (Record.clock20 17 k)
def unit (ψ : ChartMap K) (k : Fin 17) :=
  (realEval ψ (fun x => Real.cos (theta k x.val)),
   realEval ψ (fun x => Real.sin (theta k x.val)))

theorem unit_dot (ψ : ChartMap K) (k : Fin 17) :
    dot (unit ψ k) (unit ψ k) = 1 := by
  unfold unit dot
  rw [← map_mul,← map_mul,← map_add,← map_one (realEval ψ)]
  apply congrArg (realEval ψ)
  funext x
  simpa only [Pi.mul_apply,Pi.add_apply,Pi.one_apply,sq] using Real.cos_sq_add_sin_sq (theta k x.val)

theorem factor_face (ψ : ChartMap K) (k : Fin 17) :
    (tickK ψ k).c.u = scale (mag ψ) (unit ψ k) := by
  unfold scale mag unit
  rw [← map_mul,← map_mul]
  rfl

theorem mag_relation (ψ : ChartMap K) : (mag ψ * mag ψ + 1) * (raw ψ 5 * raw ψ 5) =
    mag ψ * mag ψ := by
  have e : raw ψ 5 = realEval ψ (fun x => Real.sin (x.val 5)) := by
    change realEval ψ (fun x => Real.sin (turnAngle 5 x.val)) = _
    simp [turnAngle,turnIndex]
  unfold mag
  rw [e,← map_mul,← map_mul,← map_one (realEval ψ),← map_add,← map_mul]
  apply congrArg (realEval ψ)
  funext x
  have hc : Real.cos (x.val 5) ≠ 0 := (Real.cos_pos_of_mem_Ioo (x.property.1.chart.wedge 2)).ne'
  simp only [Pi.mul_apply,Pi.add_apply,Pi.one_apply,Real.tan_eq_sin_div_cos]
  field_simp
  linear_combination Real.sin (x.val 5)^2 * Real.sin_sq_add_cos_sq (x.val 5)

theorem Frame.mag_moves [CharZero K] (b : Frame ψ) (h : Specialization.Faithful ψ)
    (nz : mag ψ ≠ 0) : (b.D 5).D (mag ψ) ≠ 0 := by
  let δ := b.D 5
  have x : raw ψ 5 ≠ 0 := by
    intro z
    have e := mag_relation ψ
    rw [z,zero_mul,mul_zero] at e
    exact mul_ne_zero nz nz e.symm
  have a : mag ψ * mag ψ + 1 ≠ 0 := by
    intro z
    have e := mag_relation ψ
    rw [z,zero_mul] at e
    exact mul_ne_zero nz nz e.symm
  have dx : δ.D (raw ψ 5) ≠ 0 := b.raw_motion h 5
  intro z
  have e := congrArg δ.D (mag_relation ψ)
  simp only [δ.mul,δ.add,δ.one,show δ.D (mag ψ) = 0 from z,zero_mul,mul_zero,add_zero,zero_add] at e
  have s := (mul_eq_zero.mp e).resolve_left a
  apply mul_ne_zero (mul_ne_zero (two_ne_zero (α:=K)) dx) x
  linear_combination s

theorem Frame.mag_fixed (b : Frame ψ) : (b.D 11).D (mag ψ) = 0 := by
  apply b.frozen 11 (fun x => Real.tan (x 5))
  · intro x h
    have p : AnalyticAt ℝ (fun y : Params => y 5) x := (Record.unpackAnalytic x).tilt 2
    simp only [Real.tan_eq_sin_div_cos]
    exact (Real.analyticAt_sin.comp p).div (Real.analyticAt_cos.comp p)
      (Real.cos_pos_of_mem_Ioo (h.1.chart.wedge 2)).ne'
  intro x t
  simp [move_apply]

#print axioms unit_dot
#print axioms factor_face
#print axioms mag_relation
#print axioms Frame.mag_moves
#print axioms Frame.mag_fixed
end Wedge.Tangent
