import ClockTransport
import NativePersistence
import Mathlib.Analysis.Calculus.InverseFunctionTheorem.FDeriv
import Mathlib.Analysis.Normed.Module.FiniteDimension

/-! Recover a local change of parameters from persistent alternative
solutions. No differentiable selection is assumed. An isolated coincidence
of two records does not suffice. -/
noncomputable section
open Filter Topology Matrix
namespace Wedge.ClockKernel
open Wedge.NativeRank Wedge.AnalyticOptics

def readings (x : V) : Range34 := fun i => output i x

theorem read_analytic {x : V} (hx : x ∈ PhysicalDomain) :
    AnalyticAt ℝ readings x :=
  AnalyticAt.pi (f := fun i => output i) (output_analytic hx)

theorem read_derivative {x : V} (hx : x ∈ PhysicalDomain) (v : V) :
    fderiv ℝ readings x v = jacobian x *ᵥ v := by
  funext i
  rw [jacobian_apply]
  exact (congrArg (fun g : V →L[ℝ] ℝ => g v)
    (fderiv_apply (read_analytic hx).differentiableAt i)).symm

/-- A rank-18 point has a differentiable local left inverse on the
34-dimensional ambient data space. A particular nonsingular projection
is not required in advance. -/
theorem regular_inverse {y : V} (hy : y ∈ PhysicalDomain)
    (r : (jacobian y).rank = 18) :
    ∃ g : Range34 → V, DifferentiableAt ℝ g (readings y) ∧
      ∀ᶠ w in 𝓝 y, g (readings w) = w := by
  obtain ⟨Q,hQ⟩ := (jacobian y).mulVecLin.exists_leftInverse_of_injective
    (LinearMap.ker_eq_bot.mpr (full_inj r))
  let P : Range34 →L[ℝ] V := LinearMap.toContinuousLinearMap Q
  let I := ContinuousLinearEquiv.refl ℝ V
  have e : P.comp (fderiv ℝ readings y) = (I : V →L[ℝ] V) := by
    apply ContinuousLinearMap.ext
    intro v
    change Q (fderiv ℝ readings y v) = v
    rw [read_derivative hy]
    exact congrArg (fun g : V →ₗ[ℝ] V => g v) hQ
  have hd : HasStrictFDerivAt (P ∘ readings) (I : V →L[ℝ] V) y := by
    rw [← e]
    exact P.hasStrictFDerivAt.comp y (read_analytic hy).hasStrictFDerivAt
  let inv := HasStrictFDerivAt.localInverse (P ∘ readings) I y hd
  have dif : DifferentiableAt ℝ inv (P (readings y)) :=
    hd.to_localInverse.hasFDerivAt.differentiableAt
  exact ⟨inv ∘ P,dif.comp (readings y) P.differentiableAt,hd.eventually_left_inverse⟩

/-- Every sufficiently small target neighborhood supplies matches for
a whole neighborhood of x. The neighborhoods can depend on one another. -/
def Persistent (x y : V) : Prop :=
  ∀ U ∈ 𝓝 y, ∀ᶠ z in 𝓝 x, ∃ w ∈ U,
    Record.trace (Record.clock20 17) z = Record.trace (Record.clock20 17) w

theorem readings_eq {x y : V}
    (eq : Record.trace (Record.clock20 17) x = Record.trace (Record.clock20 17) y) :
    readings x = readings y := by
  funext i
  have ek := congrFun eq (⟨i.val/2,by omega⟩ : Fin 17)
  change (Record.snapshot (Record.unpack x) (WitnessClock.tick (i.val/2))).screen =
    (Record.snapshot (Record.unpack y) (WitnessClock.tick (i.val/2))).screen at ek
  simp only [readings,output,ek]

theorem select_branch {x y : V} (hx : x ∈ PhysicalDomain) (hy : y ∈ PhysicalDomain)
    (ry : (jacobian y).rank = 18)
    (same : Record.trace (Record.clock20 17) x = Record.trace (Record.clock20 17) y)
    (h : Persistent x y) :
    ∃ f : V → V, f x = y ∧ DifferentiableAt ℝ f x ∧
      ∀ᶠ z in 𝓝 x, Record.trace (Record.clock20 17) z =
        Record.trace (Record.clock20 17) (f z) := by
  obtain ⟨g,d,left⟩ := regular_inverse hy ry
  have e := readings_eq same
  rw [← e] at d
  refine ⟨g ∘ readings, ?_, d.comp x (read_analytic hx).differentiableAt, ?_⟩
  · exact (congrArg g e).trans left.self_of_nhds
  obtain ⟨U,u,inv⟩ := left.exists_mem
  filter_upwards [h U u] with z hz
  obtain ⟨w,hw,eq⟩ := hz
  have v : (g ∘ readings) z = w := (congrArg g (readings_eq eq)).trans (inv w hw)
  rwa [v]

#print axioms read_analytic
#print axioms read_derivative
#print axioms regular_inverse
#print axioms select_branch
end Wedge.ClockKernel

