import TangentCommon
import TangentStatic
noncomputable section
namespace Wedge.Tangent
open Wedge.Graph Wedge.NativeRank Wedge.Witness Wedge.AnalyticOptics Wedge.Terminal
open Wedge.Mixed Wedge.Angular Wedge.LastAxis Wedge.OpticalDescent
local notation "Diff" => Wedge.EulerExponents.Derivation
set_option maxHeartbeats 2000000
set_option maxRecDepth 6000
variable {K : Type} [Field K] [Algebra ℂ K] {ψ χ : ChartMap K}
open Wedge.Flow Wedge.Impact Wedge.Ordered Wedge.Spatial Wedge.Radicals

theorem parts (ψ : ChartMap K) (k : Fin 17) (i : Fin 3) (v : Part) :
    IsAlgebraic (hardware ψ) (piece (stage (tickK ψ k) i) v) := by
  fin_cases i
  · exact cellAlg ψ (k,.first,v)
  · exact cellAlg ψ (k,.second,v)
  · exact cellAlg ψ (k,.third,v)

theorem Common.stationary {b : Frame ψ} {c : Frame χ} {j : Fin 3} {p : Fin 3 → K}
    (m : Common b c j p) (k : Fin 17) : Static (b.D (NativeRank.phase j)) (tickK χ k) := by
  have a := parts χ k
  have r := c.stationary k
  refine ⟨m.fixed (a 0 .px) (fun i => (r i).p1),m.fixed (a 0 .py) (fun i => (r i).p2),
    m.fixed (a 0 .qx) (fun i => (r i).q1),m.fixed (a 0 .qy) (fun i => (r i).q2),
    fun i => m.fixed ?_ (fun l => (r l).glass i),
    fun i => m.fixed (a i .d) (fun l => (r l).length i),
    fun i => m.fixed ?_ (fun l => (r l).norm i)⟩
  · exact ((a i .H).mul (a i .H)).add
      (((a i .qx).mul (a i .qx)).add ((a i .qy).mul (a i .qy)))
  · exact ((a i .ux).mul (a i .ux)).add ((a i .uy).mul (a i .uy))

omit [Algebra ℂ K] in
theorem stationary_scaled {δ : Diff K} {X : Tick K} (s : Static δ X) (v : K) :
    Static (scaled v δ) X := by
  have e {x : K} (h : δ.D x = 0) : (scaled v δ).D x = 0 :=
    (congrArg (v * ·) h).trans (mul_zero _)
  exact ⟨e s.p1,e s.p2,e s.q1,e s.q2,fun i => e (s.glass i),fun i => e (s.length i),
    fun i => e (s.norm i)⟩

#print axioms Common.stationary
#print axioms stationary_scaled
end Wedge.Tangent
