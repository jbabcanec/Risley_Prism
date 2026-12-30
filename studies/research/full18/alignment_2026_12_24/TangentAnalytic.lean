import TangentQuotient
import SpecLink
import Mathlib.Analysis.Calculus.FDeriv.Mul

/-! A faithful generic point of the analytic chart records the
differential of every analytic coordinate without ambiguity. -/
noncomputable section
namespace Wedge.Tangent
open Wedge.Specialization Wedge.Graph Wedge.Witness Wedge.AnalyticOptics
open Filter Topology
variable {K : Type} [Field K] [Algebra ℂ K]
set_option maxHeartbeats 1700000
abbrev Params := Record.Parameters
abbrev ChartMap (K : Type) [Field K] [Algebra ℂ K] := (ChartPt → ℂ) →ₐ[ℂ] K

def ev (ψ : ChartMap K) (f : Params → ℂ) := ψ (restrict allowed f)
def partialAt (j : Fin 18) (f : Params → ℂ) (x : Params) : ℂ :=
  fderiv ℝ f x (Pi.single j 1)

def analyticJet (ψ : ChartMap K) (j : Fin 18) (a b : K) : Prop :=
  ∃ f : Params → ℂ, AnalyticOnNhd ℝ f allowed ∧ ev ψ f = a ∧ ev ψ (partialAt j f) = b

theorem partial_rule {ψ : ChartMap K} (h : Specialization.Faithful ψ)
    (j : Fin 18) : Rule (analyticJet ψ j) := by
  have eq {f g : Params → ℂ} (atU : ∀ x ∈ allowed, f x = g x) : ev ψ f = ev ψ g :=
    congrArg ψ (funext fun x => atU x.val x.property)
  have z (c : ℂ) : ev ψ (partialAt j (fun _ => c)) = 0 := by
    unfold ev
    rw [show restrict allowed (partialAt j (fun _ => c)) = 0 by
      funext x
      simp [restrict,partialAt],map_zero]
  refine ⟨⟨fun _ => 0,analyticOnNhd_const,ψ.map_zero,z _⟩,
    ⟨fun _ => 1,analyticOnNhd_const,ψ.map_one,z _⟩,?_,?_,?_,?_⟩
  · rintro _ _ _ _ ⟨f,af,rfl,rfl⟩ ⟨g,ag,rfl,rfl⟩
    refine ⟨f+g,af.add ag,ψ.map_add _ _,?_⟩
    refine (eq (g:=partialAt j f + partialAt j g) ?_).trans (ψ.map_add _ _)
    intro x hx
    simp only [partialAt,Pi.add_apply]
    rw [((af x hx).differentiableAt.hasFDerivAt.add
      (ag x hx).differentiableAt.hasFDerivAt).fderiv]
    rfl
  · rintro _ _ ⟨f,af,rfl,rfl⟩
    refine ⟨-f,af.neg,ψ.map_neg _,?_⟩
    refine (eq (g:=-partialAt j f) ?_).trans (ψ.map_neg _)
    intro x hx
    simp only [partialAt,Pi.neg_apply]
    rw [(af x hx).differentiableAt.hasFDerivAt.neg.fderiv]
    rfl
  · rintro _ _ _ _ ⟨f,af,rfl,rfl⟩ ⟨g,ag,rfl,rfl⟩
    refine ⟨f*g,af.mul ag,ψ.map_mul _ _,?_⟩
    refine (eq (g:=partialAt j f*g+f*partialAt j g) ?_).trans ?_
    · intro x hx
      simp only [partialAt,Pi.add_apply,Pi.mul_apply]
      rw [((af x hx).differentiableAt.hasFDerivAt.mul
        (ag x hx).differentiableAt.hasFDerivAt).fderiv]
      simp [mul_comm,add_comm]
    · unfold ev
      rw [← map_mul,← map_mul,← map_add]
      rfl
  · rintro _ _ _ ⟨f,af,rfl,rfl⟩ ⟨g,ag,e,rfl⟩
    have zero : ev ψ (g-f) = 0 := (ψ.map_sub _ _).trans (sub_eq_zero.mpr e)
    have id := h (g-f) (ag.sub af) zero
    apply eq
    intro x hx
    have same : g =ᶠ[𝓝 x] f := by
      filter_upwards [allowed_open.mem_nhds hx] with y hy
      exact sub_eq_zero.mp (id y hy)
    unfold partialAt
    rw [same.fderiv_eq]

#print axioms partial_rule
end Wedge.Tangent
