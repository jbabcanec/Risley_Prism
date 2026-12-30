import GraphLift

/-! Screen equality is automatic for observation-preserving embeddings.
The stage table itself, including the height of the exit point, is mapped
through the exact screen expression in the observation field. -/
noncomputable section
namespace Wedge.Graph
open Wedge.AnalyticOptics Wedge.Terminal Wedge.LastAxis Wedge.OpticalDescent
open Wedge.Witness Wedge.NativeRank
set_option maxHeartbeats 2000000
set_option maxRecDepth 4000

variable {K : Type} [Field K] [Algebra ℂ K]

theorem evaluated_screen (ψ : (ChartPt → ℂ) →ₐ[ℂ] K) (s : ChartPt → StageInput) :
    (evalStage ψ s).y =
    (realEval ψ (fun t => (s t).y.1),realEval ψ (fun t => (s t).y.2)) := by
  let ρ := realEval ψ
  have add (x y : ChartPt → ℝ) : ρ (fun t => x t + y t) = ρ x + ρ y := map_add ρ x y
  have sub (x y : ChartPt → ℝ) : ρ (fun t => x t - y t) = ρ x - ρ y := map_sub ρ x y
  have mul (x y : ChartPt → ℝ) : ρ (fun t => x t * y t) = ρ x * ρ y := map_mul ρ x y
  have div (x y : ChartPt → ℝ) : ρ (fun t => x t / y t) = ρ x / ρ y := by
    change ρ (x / y) = _
    rw [div_eq_mul_inv,map_mul,evalInv,div_eq_mul_inv]
  have three : ρ (fun _ => 3) = 3 := map_ofNat ρ 3
  change _ = (ρ _,ρ _)
  simp only [evalStage,Stage.y,spot,StageInput.y,StageInput.exitPoint,StageInput.innerLength,
    StageInput.outerLength,StageInput.Q,StageInput.r,advance,inside,outside,add,sub,mul,div,three]
  rfl

theorem screen_map {F G L : Type} [Field F] [Field G] [Field L] [Algebra F G]
    [Algebra F L] (f : G →ₐ[F] L) (X : Tick G) :
    (liftTick f X).c.y = (f X.c.y.1, f X.c.y.2) := by
  simp [liftTick,mapStage,Stage.y,spot,advance,inside,outside,map_ofNat]

theorem screen_mem (ψ : (ChartPt → ℂ) →ₐ[ℂ] K) (k : Fin 17) :
    (tickK ψ k).c.y.1 ∈ observations ψ ∧ (tickK ψ k).c.y.2 ∈ observations ψ := by
  have stored (i : Fin 34) : realEval ψ (fun t => output i t.val) ∈ observations ψ :=
    IntermediateField.subset_adjoin ℂ _ (Set.mem_range_self i)
  change (evalStage ψ (fun t => (snap k t).three)).y.1 ∈ observations ψ ∧
    (evalStage ψ (fun t => (snap k t).three)).y.2 ∈ observations ψ
  rw [evaluated_screen]
  constructor
  · have e := stored ⟨2*k.val, by omega⟩
    simp only [output, axis, show 2*k.val / 2 = k.val by omega,
      show 2*k.val % 2 = 0 by omega] at e
    exact e
  · have e := stored ⟨2*k.val+1, by omega⟩
    simp only [output, axis, show (2*k.val+1) / 2 = k.val by omega,
      show (2*k.val+1) % 2 = 1 by omega] at e
    exact e

theorem screen_fixed {ψ : (ChartPt → ℂ) →ₐ[ℂ] K} {L : Type} [Field L]
    [Algebra (observations ψ) L]
    (f g : (liftField ψ) →ₐ[observations ψ] L) (k : Fin 17) :
    (liftTick f (lifted ψ k)).c.y = (liftTick g (lifted ψ k)).c.y := by
  have fixed (v : liftField ψ) (h : (liftField ψ).val v ∈ observations ψ) : f v = g v := by
    let z : observations ψ := ⟨_,h⟩
    have eq : v = algebraMap (observations ψ) (liftField ψ) z := by
      rfl
    rw [eq,AlgHom.commutes,AlgHom.commutes]
  have eq : (tickK ψ k).c.y = ((liftField ψ).val (lifted ψ k).c.y.1,
      (liftField ψ).val (lifted ψ k).c.y.2) := screen_map (liftField ψ).val (lifted ψ k)
  have mem := screen_mem ψ k
  rw [eq] at mem
  rw [screen_map,screen_map]
  exact Prod.ext (fixed _ mem.1) (fixed _ mem.2)

#print axioms evaluated_screen
#print axioms screen_map
#print axioms screen_mem
#print axioms screen_fixed
end Wedge.Graph

