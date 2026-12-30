import NativePath
import Mathlib.Analysis.SpecialFunctions.Trigonometric.ArctanDeriv
import Mathlib.Analysis.SpecialFunctions.Sqrt
import Mathlib.Tactic.FinCases

/-! The physical paths realizing the analytic columns have
differentiable velocities in the actual native coordinates. -/
noncomputable section
open Filter Topology
namespace Wedge.Witness
open Wedge.AnalyticOptics Wedge.GermJet Wedge.Jet
set_option maxHeartbeats 1300000

private def D (f : ℝ → ℝ) := DifferentiableAt ℝ f 0

private theorem vary (a : A) :
    ∀ᶠ t in 𝓝[>] (0:ℝ), D (fun s => ev (t,s) a) :=
  ((vertical_spec a).filter_mono nhdsWithin_le_nhds).mono fun _ h => h.differentiableAt

structure SmoothRotor (w : ℝ → Record.Rotor) : Prop where
  speed : DifferentiableAt ℝ (fun s => (w s).speed) 0
  wedge : DifferentiableAt ℝ (fun s => (w s).wedge) 0
  phase : DifferentiableAt ℝ (fun s => (w s).phase) 0
  glass : DifferentiableAt ℝ (fun s => (w s).glass) 0

structure SmoothNative (w : ℝ → Record.Native) : Prop where
  rot : ∀ i, SmoothRotor (fun s => (w s).rotor i)
  distance : DifferentiableAt ℝ (fun s => (w s).distance) 0
  gap : DifferentiableAt ℝ (fun s => (w s).gap) 0
  ax : DifferentiableAt ℝ (fun s => (w s).beam.1) 0
  ay : DifferentiableAt ℝ (fun s => (w s).beam.2) 0
  px : DifferentiableAt ℝ (fun s => (w s).offset.1) 0
  py : DifferentiableAt ℝ (fun s => (w s).offset.2) 0

private theorem turn (i j : ℕ) (a n : A) :
    ∀ᶠ t in 𝓝[>] (0:ℝ), SmoothRotor (fun s => witnessRotor i j (t,s) a n) := by
  filter_upwards [vary a, vary n] with t ha hn
  unfold D at ha hn
  have con (x : ℝ) : DifferentiableAt ℝ (fun _ : ℝ => x) 0 := differentiableAt_const _
  have idd : DifferentiableAt ℝ (fun x : ℝ => x) 0 := differentiableAt_id
  have x : DifferentiableAt ℝ (fun s => radial i j (t,s)) 0 :=
    (con (t * (delta j (4+i) : ℝ))).fun_mul idd
  have y : DifferentiableAt ℝ (fun s => lateral i j (t,s)) 0 :=
    (con (t * (delta j (7+i) : ℝ))).fun_mul idd
  have root := ((con 1).fun_add (y.pow 2)).sqrt (by dsimp; positivity)
  exact ⟨con _, ((((con t).fun_mul ha).fun_mul ((con 1).fun_add x)).fun_mul root).arctan,
    y.arctan, hn⟩

private theorem angles (x : Vec A) :
    ∀ᶠ t in 𝓝[>] (0:ℝ), D (fun s => (launchAngles x (t,s)).1) ∧
      D (fun s => (launchAngles x (t,s)).2) := by
  have path : ContinuousAt (fun t : ℝ => (t,(0:ℝ))) 0 :=
    continuousAt_id.prodMk_nhds continuousAt_const
  have nz : (sourceZ x).val 0 ≠ 0 := by
    have e : ev 0 eps = 0 := rfl
    change Real.sqrt (sourceRadicand x 0) ≠ 0
    simp [sourceRadicand, sourceQ, scale, dot, e]
  have near : ∀ᶠ t in 𝓝 (0:ℝ), ev (t,0) (sourceZ x) ≠ 0 :=
    path.eventually ((analytic (sourceZ x)).continuousAt.eventually_ne nz)
  filter_upwards [vary (eps*x.1),vary (eps*x.2),vary (sourceZ x),
    near.filter_mono nhdsWithin_le_nhds] with t ha hb hz h
  unfold D at ha hb hz
  exact ⟨(ha.fun_div hz h).arctan, (hb.fun_div hz h).arctan⟩

theorem smoothPath (j : ℕ) :
    ∀ᶠ t in 𝓝[>] (0:ℝ), SmoothNative (fun s => nativePath j (t,s)) := by
  let c := family 0 j
  filter_upwards [turn 0 j (c.l*c.i) c.n₁, turn 1 j (c.m*c.j) c.n₂,
    turn 2 j (c.n*c.k) c.n₃, vary c.dist, vary c.gap, angles c.x,
    vary c.origin.1, vary c.origin.2] with t h0 h1 h2 hd hg ha hp hq
  refine ⟨?_,hd,hg,ha.1,ha.2,hp,hq⟩
  intro i
  fin_cases i
  · exact h0
  · exact h1
  · exact h2

#print axioms smoothPath
end Wedge.Witness
