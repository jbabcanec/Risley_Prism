import FiniteChart
import Mathlib.Topology.MetricSpace.HausdorffDimension
import Mathlib.Analysis.Analytic.IteratedFDeriv
import Mathlib.Analysis.Analytic.Uniqueness
import Mathlib.Analysis.Calculus.InverseFunctionTheorem.FDeriv

/-! A zero of a nontrivial analytic function on a connected parameter
chart has some finite positive order, independently at each point. -/
noncomputable section
namespace Wedge.Dimension
open Set Filter Topology Wedge.AnalyticOptics.Record
set_option maxHeartbeats 1800000
set_option maxRecDepth 4000
variable {f : Parameters → ℝ} {U : Set Parameters} {x : Parameters}

theorem vanishing_jet (a : AnalyticAt ℝ f x)
    (zero : ∀ n, iteratedFDeriv ℝ n f x = 0) :
    f =ᶠ[𝓝 x] fun _ => (0:ℝ) := by
  obtain ⟨p,r,h⟩ := a
  have near : ∀ᶠ y in 𝓝 x, y - x ∈ Metric.eball 0 r := by
    have c : ContinuousAt (fun y : Parameters => y - x) x :=
      continuousAt_id.sub continuousAt_const
    apply c.preimage_mem_nhds
    rw [sub_self]
    exact Metric.eball_mem_nhds _ h.r_pos
  filter_upwards [near] with y hy
  have e (n : ℕ) : p n (fun _ => y - x) = 0 := by
    have d := h.factorial_smul (y - x) n
    rw [zero n,zero_apply,nsmul_eq_mul] at d
    exact (mul_eq_zero.mp d).resolve_left (by positivity)
  have s := h.hasSum hy
  rw [add_sub_cancel] at s
  simp only [e] at s
  exact s.unique hasSum_zero

theorem finite_order (a : AnalyticOnNhd ℝ f U) (conn : IsPreconnected U)
    (nz : ∃ z ∈ U, f z ≠ 0) (hx : x ∈ U) (fx : f x = 0) :
    ∃ n, iteratedFDeriv ℝ n f x = 0 ∧ iteratedFDeriv ℝ (n+1) f x ≠ 0 := by
  classical
  have some : ∃ n, iteratedFDeriv ℝ n f x ≠ 0 := by
    by_contra! h
    obtain ⟨z,hz,nonzero⟩ := nz
    exact nonzero (a.eqOn_of_preconnected_of_eventuallyEq analyticOnNhd_const conn
      hx (vanishing_jet (a x hx) h) hz)
  have m := Nat.find_spec some
  have pos : Nat.find some ≠ 0 := by
    intro e
    rw [e] at m
    apply m
    exact ContinuousMultilinearMap.ext fun v => by rw [iteratedFDeriv_zero_apply,fx]; rfl
  obtain ⟨n,hn⟩ := Nat.exists_eq_succ_of_ne_zero pos
  rw [hn] at m
  exact ⟨n,Classical.byContradiction (Nat.find_min some (by omega : n < Nat.find some)),m⟩

#print axioms vanishing_jet
#print axioms finite_order
end Wedge.Dimension
