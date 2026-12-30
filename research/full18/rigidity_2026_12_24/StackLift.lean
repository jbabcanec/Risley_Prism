import ScreenLink

/-! A lifted optical tick respects the consecutive intersections, outgoing
momenta and common nonzero gap of the native three-stage model. These
properties persist under every embedding over the observed scalars. -/
noncomputable section
namespace Wedge.Graph
open Wedge.AnalyticOptics Wedge.Terminal Wedge.LastAxis Wedge.OpticalDescent Wedge.Spatial
set_option maxHeartbeats 1800000
set_option maxRecDepth 4000

variable {K : Type} [Field K] [Algebra ℂ K]

/-- Pointwise nonvanishing is enough to survive evaluation in the field:
the reciprocal exists already in the ring of all real-valued functions. -/
theorem never_zero (ψ : (ChartPt → ℂ) →ₐ[ℂ] K) (v : ChartPt → ℝ)
    (h : ∀ t, v t ≠ 0) : realEval ψ v ≠ 0 := by
  have eq : v * v⁻¹ = 1 := by
    funext t
    exact mul_inv_cancel₀ (h t)
  have e : realEval ψ v * realEval ψ v⁻¹ = 1 := by rw [← map_mul,eq,map_one]
  exact left_ne_zero_of_mul_eq_one e

theorem evalOutgoing (ψ : (ChartPt → ℂ) →ₐ[ℂ] K) (s : ChartPt → StageInput) :
    let a := evalStage ψ s
    (realEval ψ (fun t => (s t).Q.1),realEval ψ (fun t => (s t).Q.2)) =
      advance a.q (a.H - a.Z) a.u := by
  let ρ := realEval ψ
  have add (x y : ChartPt → ℝ) : ρ (fun t => x t + y t) = ρ x + ρ y := map_add ρ x y
  have sub (x y : ChartPt → ℝ) : ρ (fun t => x t - y t) = ρ x - ρ y := map_sub ρ x y
  have mul (x y : ChartPt → ℝ) : ρ (fun t => x t * y t) = ρ x * ρ y := map_mul ρ x y
  change (ρ _,ρ _) = _
  simp only [evalStage,StageInput.Q,advance,add,sub,mul]
  rfl

theorem evaluated_stack (ψ : (ChartPt → ℂ) →ₐ[ℂ] K) (k : Fin 17) :
    Stack (tickK ψ k).a (tickK ψ k).b (tickK ψ k).c := by
  refine ⟨(evaluated_screen ψ (fun t => (snap k t).one)).symm,
    (evaluated_screen ψ (fun t => (snap k t).two)).symm,
    evalOutgoing ψ (fun t => (snap k t).one),
    evalOutgoing ψ (fun t => (snap k t).two),rfl,?_⟩
  exact never_zero ψ (fun t => (snap k t).one.ell)
    (fun t => (t.property.1.strict k).v₁.spacing.ne')

theorem stack_map_iff {F G L : Type} [Field F] [Field G] [Field L]
    [Algebra F G] [Algebra F L] (f : G →ₐ[F] L) (X : Tick G) :
    Stack (liftTick f X).a (liftTick f X).b (liftTick f X).c ↔ Stack X.a X.b X.c := by
  have inj (x y : G) : f x = f y ↔ x = y := f.injective.eq_iff
  have pos (a b : Stage G) :
      (mapStage f b).p = (mapStage f a).y ↔ b.p = a.y := by
    have ey : (mapStage f a).y = (f a.y.1,f a.y.2) := screen_map f ⟨a,a,a⟩
    rw [ey]
    simp only [mapStage,Prod.ext_iff,inj]
  have dir (a b : Stage G) :
      (mapStage f b).q = advance (mapStage f a).q
        ((mapStage f a).H - (mapStage f a).Z) (mapStage f a).u ↔
      b.q = advance a.q (a.H - a.Z) a.u := by
    simp only [Prod.ext_iff,mapStage,advance,← map_sub,← map_mul,← map_add,inj]
  have gap : (mapStage f X.a).d ≠ 0 ↔ X.a.d ≠ 0 := by
    change f X.a.d ≠ 0 ↔ _
    rw [map_ne_zero_iff f f.injective]
  have spacing : (mapStage f X.a).d = (mapStage f X.b).d ↔ X.a.d = X.b.d :=
    f.injective.eq_iff
  constructor
  · intro h
    exact ⟨(pos _ _).mp h.point2,(pos _ _).mp h.point3,(dir _ _).mp h.air2,
      (dir _ _).mp h.air3,spacing.mp h.spacing,gap.mp h.gap⟩
  · intro h
    exact ⟨(pos _ _).mpr h.point2,(pos _ _).mpr h.point3,(dir _ _).mpr h.air2,
      (dir _ _).mpr h.air3,spacing.mpr h.spacing,gap.mpr h.gap⟩

theorem lifted_stack (ψ : (ChartPt → ℂ) →ₐ[ℂ] K) (k : Fin 17) :
    Stack (lifted ψ k).a (lifted ψ k).b (lifted ψ k).c := by
  apply (stack_map_iff (liftField ψ).val (lifted ψ k)).mp
  exact evaluated_stack ψ k

theorem embedded_stack {ψ : (ChartPt → ℂ) →ₐ[ℂ] K} {L : Type} [Field L]
    [Algebra (observations ψ) L] (f : (liftField ψ) →ₐ[observations ψ] L) (k : Fin 17) :
    Stack (liftTick f (lifted ψ k)).a (liftTick f (lifted ψ k)).b
      (liftTick f (lifted ψ k)).c :=
  (stack_map_iff f _).mpr (lifted_stack ψ k)

#print axioms never_zero
#print axioms evalOutgoing
#print axioms evaluated_stack
#print axioms stack_map_iff
#print axioms lifted_stack
#print axioms embedded_stack
end Wedge.Graph
