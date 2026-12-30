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

theorem Frame.hold_index (b : Frame ψ) (k : Fin 17) (i : Fin 3) (j : Fin 18)
    (ne : Fin.castLE (by decide : 3 ≤ 18) i + 9 ≠ j) :
    (b.D j).D (indexSq (stage (tickK ψ k) i)) = 0 := by
  rw [glass_sq]
  let f (x : Params) := ((Record.unpack x).rotor i).glass
  apply b.frozen _ (fun x => f x*f x)
  · intro x _
    exact ((Record.unpackAnalytic x).index i).mul ((Record.unpackAnalytic x).index i)
  intro x t
  simp only [f,Record.unpack,move_apply,if_neg ne,add_zero]

theorem Frame.glass_moves [CharZero K] (b : Frame ψ) (k : Fin 17)
    (h : Specialization.Faithful ψ) (rx : PhysicalTick (tickK ψ k)) :
    (b.D 11).D (indexSq (tickK ψ k).c) ≠ 0 := by
  have eq : indexSq (tickK ψ k).c = raw ψ 13 * raw ψ 13 := by
    have e := glass_sq ψ k 2
    rw [show (fun t : ChartPt => ((Record.unpack t.val).rotor 2).glass *
        ((Record.unpack t.val).rotor 2).glass) =
      (fun t : ChartPt => t.val 11) * (fun t => t.val 11) from rfl,map_mul] at e
    exact e
  have nz : raw ψ 13 ≠ 0 := by
    intro z
    apply rx.fc.nn
    rw [eq,z,mul_zero]
  have d : (b.D 11).D (raw ψ 13) ≠ 0 := b.raw_motion h 13
  rw [eq,(b.D 11).mul]
  intro z
  apply mul_ne_zero (mul_ne_zero (two_ne_zero (α:=K)) d) nz
  linear_combination z

theorem Frame.hold_face (b : Frame ψ) (k : Fin 17) (i : Fin 3) (j : Fin 18)
    (ne : Fin.castLE (by decide : 3 ≤ 18) i ≠ j)
    (w : Fin.castLE (by decide : 3 ≤ 18) i + 3 ≠ j)
    (p : Fin.castLE (by decide : 3 ≤ 18) i + 6 ≠ j) :
    (b.D j).D (faceVar ψ k i).1 = 0 ∧ (b.D j).D (faceVar ψ k i).2 = 0 := by
  let t := Record.clock20 17 k
  let f := u i t
  have fix (x : Params) (s : ℝ) : f (move x j s) = f x := by
    simp only [f,u,Record.face,Record.angle,Record.unpack,move_apply,if_neg ne,if_neg w,
      if_neg p,add_zero]
  unfold faceVar
  rw [stage_u]
  exact ⟨b.frozen j (fun x => (f x).1) (fun x hx =>
    (analyticAt_fst (p := f x) (𝕜:=ℝ)).comp (f:=f) (uAt i t x hx))
    (fun x s => congrArg Prod.fst (fix x s)),
    b.frozen j (fun x => (f x).2) (fun x hx =>
    (analyticAt_snd (p := f x) (𝕜:=ℝ)).comp (f:=f) (uAt i t x hx))
    (fun x s => congrArg Prod.snd (fix x s))⟩

#print axioms Frame.hold_index
#print axioms Frame.glass_moves
#print axioms Frame.hold_face
end Wedge.Tangent
