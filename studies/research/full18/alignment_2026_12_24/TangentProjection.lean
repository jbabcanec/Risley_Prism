import TangentStatic
import MixedData
noncomputable section
namespace Wedge.Tangent
open Wedge.Graph Wedge.NativeRank Wedge.Witness Wedge.AnalyticOptics Wedge.Terminal
open Wedge.Mixed Wedge.Angular Wedge.LastAxis Wedge.OpticalDescent
local notation "Diff" => Wedge.EulerExponents.Derivation
set_option maxHeartbeats 2000000
set_option maxRecDepth 6000
variable {K : Type} [Field K] [Algebra ℂ K] {ψ χ : ChartMap K}
open Wedge.Flow Wedge.Impact Wedge.Ordered Wedge.Spatial Wedge.Radicals

omit [Algebra ℂ K] in
theorem of_frozen (δ : Diff K) {x : K} (h : (frozen δ).mem x) : δ.D x = 0 := by
  obtain ⟨y,rfl⟩ := h
  exact y.property

theorem angular_projection [CharZero K] (b : Frame ψ) (k : Fin 17)
    (rx : PhysicalTick (tickK ψ k)) :
    let a := (tickK ψ k).c
    let r := dot a.u a.q
    let t := r*r - dot a.u a.u * (indexSq a - 1)
    r ≠ 0 ∧ t ≠ 0 ∧ t + dot a.u a.u * a.H * a.H ≠ 0 := by
  intro a r t
  let δ := b.D (NativeRank.phase 2)
  have st := b.stationary k 2
  have f := st.last (isq (K:=K)) rx
    ((b.rotate k 0 2).trans (if_neg (by decide : (0 : Fin 3) ≠ 2)))
    ((b.rotate k 1 2).trans (if_neg (by decide : (1 : Fin 3) ≠ 2)))
  have qx : δ.D a.q.1 = 0 := of_frozen δ f.q.1
  have qy : δ.D a.q.2 = 0 := of_frozen δ f.q.2
  have hd : δ.D a.H = 0 := of_frozen δ f.H
  have ux : δ.D a.u.1 = -a.u.2 := (b.variation k 2 2).1.trans (if_pos rfl)
  have uy : δ.D a.u.2 = a.u.1 := (b.variation k 2 2).2.trans (if_pos rfl)
  have dr : δ.D r = -det a.q a.u := by
    unfold r dot det
    rw [δ.add,δ.mul,δ.mul,ux,uy,qx,qy]
    ring
  have nr : δ.D r ≠ 0 := by rw [dr]; exact neg_ne_zero.mpr rx.gc.qu
  have rr : r ≠ 0 := by intro h; apply nr; rw [h,δ.zero]
  have dn : δ.D (dot a.u a.u) = 0 := st.norm 2
  have di : δ.D (indexSq a) = 0 := st.glass 2
  have dt : δ.D t = 2 * δ.D r * r := by
    unfold t
    rw [δ.sub,δ.mul,δ.mul,dn,δ.sub,di,δ.one]
    ring
  have nt : δ.D t ≠ 0 := by rw [dt]; exact mul_ne_zero (mul_ne_zero two_ne_zero nr) rr
  refine ⟨rr,fun h => nt (by rw [h,δ.zero]),?_⟩
  intro h
  apply nt
  have w := congrArg δ.D h
  rw [δ.add,δ.mul,δ.mul,dn,hd,δ.zero] at w
  simpa using w

#print axioms angular_projection
end Wedge.Tangent
