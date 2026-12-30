import TangentFields
import TangentAnalytic
import TangentExtend
import Mathlib.Analysis.Calculus.FDeriv.Symmetric

/-! Every real coordinate differential extends to the ambient
field. The extensions commute on analytic data and hence on all
elements algebraic over the observed coordinates. -/
noncomputable section
namespace Wedge.Tangent
open Wedge.Specialization Wedge.Graph Wedge.Witness Wedge.AnalyticOptics
local notation "Diff" => Wedge.EulerExponents.Derivation
set_option maxHeartbeats 1800000
set_option maxRecDepth 4000
variable {K : Type} [Field K] [Algebra ℂ K]

structure Frame (ψ : ChartMap K) where
  D : Fin 18 → Diff K
  applied : ∀ j f, AnalyticOnNhd ℝ f allowed →
    (D j).D (ev ψ f) = ev ψ (partialAt j f)

theorem frame [CharZero K] {ψ : ChartMap K} (h : Specialization.Faithful ψ) :
    Nonempty (Frame ψ) := by
  have ex (j : Fin 18) := (partial_rule h j).partial_field.extend
  choose D ok using ex
  exact ⟨D,fun j f af => ok j _ _ ((partial_rule h j).include_value ⟨f,af,rfl,rfl⟩)⟩

variable {ψ : ChartMap K} (b : Frame ψ)

theorem Frame.scalar (j : Fin 18) (z : ℂ) :
    (b.D j).D (algebraMap ℂ K z) = 0 := by
  have e : ev ψ (fun _ => z) = algebraMap ℂ K z := ψ.commutes z
  rw [← e,b.applied _ _ analyticOnNhd_const]
  unfold ev
  rw [show restrict allowed (partialAt j (fun _ => z)) = 0 by
    funext x
    simp [restrict,partialAt],map_zero]

theorem Frame.real (j : Fin 18) (f : Params → ℝ) (h : AnalyticOnNhd ℝ f allowed) :
    (b.D j).D (realEval ψ (fun t => f t.val)) =
      realEval ψ (fun t => fderiv ℝ f t.val (Pi.single j 1)) := by
  let g := Complex.ofRealCLM
  have a : AnalyticOnNhd ℝ (g ∘ f) allowed := fun x hx =>
    (g.analyticAt _).comp (f:=f) (h x hx)
  change (b.D j).D (ev ψ (g ∘ f)) = _
  rw [b.applied _ _ a]
  apply congrArg ψ
  funext t
  change fderiv ℝ (g ∘ f) t.val (Pi.single j 1) = g (fderiv ℝ f t.val (Pi.single j 1))
  rw [fderiv_comp t.val g.differentiableAt (h _ t.property).differentiableAt,g.fderiv]
  rfl

theorem second (j : Fin 18) {f : Params → ℂ} (h : AnalyticOnNhd ℝ f allowed) :
    AnalyticOnNhd ℝ (partialAt j f) allowed := by
  intro x hx
  exact ((ContinuousLinearMap.apply ℝ ℂ (Pi.single j 1 : Params)).analyticAt _).comp
    (f:=fderiv ℝ f) (h x hx).fderiv

theorem twice (i j : Fin 18) {f : Params → ℂ} {x : Params} (h : AnalyticAt ℝ f x) :
    partialAt i (partialAt j f) x =
      fderiv ℝ (fderiv ℝ f) x (Pi.single i 1) (Pi.single j 1) := by
  let g := ContinuousLinearMap.apply ℝ ℂ (Pi.single j 1 : Params)
  change fderiv ℝ (g ∘ fderiv ℝ f) x (Pi.single i 1) = _
  rw [fderiv_comp x g.differentiableAt h.fderiv.differentiableAt,g.fderiv]
  rfl

theorem Frame.commute (i j : Fin 18) (f : Params → ℂ)
    (h : AnalyticOnNhd ℝ f allowed) :
    (bracket (b.D i) (b.D j)).D (ev ψ f) = 0 := by
  apply sub_eq_zero.mpr
  rw [b.applied j f h,b.applied i f h,b.applied i _ (second j h),b.applied j _ (second i h)]
  apply congrArg ψ
  funext t
  change partialAt i (partialAt j f) t.val = partialAt j (partialAt i f) t.val
  have sym : IsSymmSndFDerivAt ℝ f t.val :=
    (h _ t.property).contDiffAt.isSymmSndFDerivAt le_rfl
  rw [twice i j (h _ t.property),twice j i (h _ t.property),sym]

#print axioms frame
#print axioms Frame.scalar
#print axioms Frame.real
#print axioms Frame.commute
end Wedge.Tangent
