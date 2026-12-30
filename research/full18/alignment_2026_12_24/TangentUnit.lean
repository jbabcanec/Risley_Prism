import TangentMagnitude
noncomputable section
namespace Wedge.Tangent
open Wedge.Graph Wedge.NativeRank Wedge.Witness Wedge.AnalyticOptics Wedge.Terminal
open Wedge.Mixed Wedge.Angular Wedge.LastAxis Wedge.OpticalDescent
local notation "Diff" => Wedge.EulerExponents.Derivation
set_option maxHeartbeats 2000000
set_option maxRecDepth 6000
variable {K : Type} [Field K] [Algebra ℂ K] {ψ χ : ChartMap K}
open Wedge.Flow Wedge.Impact Wedge.Ordered Wedge.Spatial Wedge.Radicals

theorem Frame.unit_fixed (b : Frame ψ) (k : Fin 17) (j : Fin 18)
    (n : j = 5 ∨ j = 11) :
    (b.D j).D (unit ψ k).1 = 0 ∧ (b.D j).D (unit ψ k).2 = 0 := by
  have a (x : Params) : AnalyticAt ℝ (theta k) x := by
    let r := Record.unpackAnalytic x
    exact ((analyticAt_const.mul (r.speed 2)).mul analyticAt_const).add (r.phase 2)
  have fix (x : Params) (t : ℝ) : theta k (move x j t) = theta k x := by
    rcases n with rfl|rfl <;> simp [theta,Record.angle,Record.unpack,move_apply]
  exact ⟨b.frozen j (fun x => Real.cos (theta k x)) (fun x _ => Real.analyticAt_cos.comp (a x))
    (fun x s => congrArg Real.cos (fix x s)),
    b.frozen j (fun x => Real.sin (theta k x)) (fun x _ => Real.analyticAt_sin.comp (a x))
    (fun x s => congrArg Real.sin (fix x s))⟩

theorem Frame.beam_fixed (b : Frame ψ) (k : Fin 17) (j : Fin 18)
    (n : j = 5 ∨ j = 11) :
    (b.D j).D (tickK ψ k).a.q.1 = 0 ∧ (b.D j).D (tickK ψ k).a.q.2 = 0 := by
  let q (x : Params) := Record.momentum (Record.unpack x)
  have a (x : Params) (hx : x ∈ allowed) :=
    Record.snapshotAnalytic (Record.unpackAnalytic x) hx.1.chart 0
  have fix (x : Params) (t : ℝ) : q (move x j t) = q x := by
    rcases n with rfl|rfl <;> simp [q,Record.momentum,Record.lengthSq,Record.slope,
      Record.unpack,move_apply]
  exact ⟨b.frozen j (fun x => (q x).1)
    (fun x h => (analyticAt_fst (p:=q x) (𝕜:=ℝ)).comp (f:=q) (a x h).q)
    (fun x t => congrArg Prod.fst (fix x t)),
    b.frozen j (fun x => (q x).2)
    (fun x h => (analyticAt_snd (p:=q x) (𝕜:=ℝ)).comp (f:=q) (a x h).q)
    (fun x t => congrArg Prod.snd (fix x t))⟩

#print axioms Frame.unit_fixed
#print axioms Frame.beam_fixed
end Wedge.Tangent
