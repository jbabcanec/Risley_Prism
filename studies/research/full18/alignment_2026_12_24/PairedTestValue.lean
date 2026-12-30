import ArbitraryInterior
import TangentStatic
import StackGeneric

/-! Analytic tests for generic inequalities at the flat, normally
incident scanner with all three glass indices equal to two. -/
noncomputable section
namespace Wedge.Paired
open Wedge.Graph Wedge.Tangent Wedge.Witness Wedge.AnalyticOptics
open Wedge.Terminal Wedge.Angular Wedge.Mixed
set_option maxHeartbeats 2000000
set_option maxRecDepth 5000
variable {K : Type} [Field K] [Algebra ℂ K] {ψ : ChartMap K}

def TestValue (ψ : ChartMap K) (x : K) (r : ℝ) : Prop :=
  ∃ f : Record.Parameters → ℝ, AnalyticOnNhd ℝ f allowed ∧
    realEval ψ (fun t => f t.val) = x ∧ f (Dimension.seed 0) = r

namespace TestValue
variable {x y : K} {r s : ℝ}

theorem add (a : TestValue ψ x r) (b : TestValue ψ y s) : TestValue ψ (x+y) (r+s) := by
  obtain ⟨f,af,rfl,rfl⟩ := a
  obtain ⟨g,ag,rfl,rfl⟩ := b
  exact ⟨fun z => f z + g z,af.add ag,map_add (realEval ψ) (fun t => f t.val)
    (fun t => g t.val),rfl⟩

theorem sub (a : TestValue ψ x r) (b : TestValue ψ y s) : TestValue ψ (x-y) (r-s) := by
  obtain ⟨f,af,rfl,rfl⟩ := a
  obtain ⟨g,ag,rfl,rfl⟩ := b
  exact ⟨fun z => f z - g z,af.sub ag,map_sub (realEval ψ) (fun t => f t.val)
    (fun t => g t.val),rfl⟩

theorem mul (a : TestValue ψ x r) (b : TestValue ψ y s) : TestValue ψ (x*y) (r*s) := by
  obtain ⟨f,af,rfl,rfl⟩ := a
  obtain ⟨g,ag,rfl,rfl⟩ := b
  exact ⟨fun z => f z * g z,af.mul ag,map_mul (realEval ψ) (fun t => f t.val)
    (fun t => g t.val),rfl⟩

theorem one (ψ : ChartMap K) : TestValue ψ 1 1 :=
  ⟨fun _ => 1,analyticOnNhd_const,map_one (realEval ψ),rfl⟩

theorem two (ψ : ChartMap K) : TestValue ψ 2 2 := by
  simpa only [one_add_one_eq_two] using (one ψ).add (one ψ)

theorem ne (a : TestValue ψ x r) (h : Specialization.Faithful ψ) (nz : r ≠ 0) :
    x ≠ 0 := by
  obtain ⟨f,af,rfl,rfl⟩ := a
  have z : Dimension.seed 0 ∈ allowed := Dimension.seed_allowed 20
  exact analytic_nonzero h f af z nz

theorem norm (ψ : ChartMap K) (f : Record.Parameters → Plane)
    (a : AnalyticOnNhd ℝ f allowed) (z : f (Dimension.seed 0) = (0,0)) :
    let q := (realEval ψ (fun t => (f t.val).1),realEval ψ (fun t => (f t.val).2))
    TestValue ψ (dot q q) 0 := by
  intro q
  have x : TestValue ψ q.1 0 := ⟨fun y => (f y).1,fun y hy => analyticAt_fst.comp (a y hy),
    rfl,congrArg Prod.fst z⟩
  have y : TestValue ψ q.2 0 := ⟨fun y => (f y).2,fun y hy => analyticAt_snd.comp (a y hy),
    rfl,congrArg Prod.snd z⟩
  simpa only [dot,zero_mul,zero_add] using (x.mul x).add (y.mul y)

end TestValue

#print axioms TestValue.ne
#print axioms TestValue.norm
end Wedge.Paired
