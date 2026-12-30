import StackLift
import Mathlib.Tactic.LinearCombination

/-! The exact incidence and transmission equations on all lifted
stages. The strict real hypotheses are used before passing to a field.
No order on the field of the embedded optical table is required. -/
noncomputable section
namespace Wedge.Graph
open Wedge.AnalyticOptics Wedge.Terminal Wedge.LastAxis Wedge.OpticalDescent
open Wedge.Radicals Wedge.Angular
set_option maxHeartbeats 3000000
set_option maxRecDepth 6000

variable {K : Type} [Field K]

structure StageFacts (a : Stage K) : Prop where
  valid : a.Valid
  unit : unitOut a
  roots : SnellRoots a (indexSq a) (a.P - a.D * (a.H - a.Z))
  flight : a.B ≠ 0
  nd : a.D ≠ 0
  nn : indexSq a ≠ 0
  nn1 : indexSq a - 1 ≠ 0

def stageCore (a : Stage K) : Prop :=
  a.H ≠ 0 ∧ a.Z ≠ 0 ∧ 1 - dot a.u a.r ≠ 0 ∧
  intersection a.p a.r a.u a.zeta ∧ unitOut a ∧ a.d - a.zeta ≠ 0 ∧
  a.D ≠ 0 ∧ indexSq a ≠ 0 ∧ indexSq a - 1 ≠ 0

theorem core_facts {a : Stage K} (h : stageCore a) : StageFacts a := by
  obtain ⟨hH,hZ,den,hit,unit,ext,nd,nn,nn1⟩ := h
  have flight : a.B ≠ 0 := by
    rw [Stage.B,← flight_eq a.p a.r a.u a.d a.zeta hit den]
    exact ext
  refine ⟨⟨hH,hZ,den,hit⟩,unit,⟨?_,?_,?_⟩,flight,nd,nn,nn1⟩
  · rw [indexSq,add_sub_cancel_right]
  · simp only [unitOut,out,advance,Stage.P,Stage.D,dot,indexSq] at unit ⊢
    linear_combination (1 + (a.u.1*a.u.1 + a.u.2*a.u.2)) * unit
  · rw [sub_sub_cancel,mul_div_cancel_left₀ _ nd,sub_sub_cancel]

theorem core_map_iff {F G L : Type} [Field F] [Field G] [Field L]
    [Algebra F G] [Algebra F L] (f : G →ₐ[F] L) (a : Stage G) :
    stageCore (mapStage f a) ↔ stageCore a := by
  have nz (x : G) : f x ≠ 0 ↔ x ≠ 0 := map_ne_zero_iff f f.injective
  have inj (x y : G) : f x = f y ↔ x = y := f.injective.eq_iff
  have one (x : G) : f x = 1 ↔ x = 1 := by rw [← map_one f,inj]
  have den : 1 - dot (mapStage f a).u (mapStage f a).r = f (1 - dot a.u a.r) := by
    simp [Stage.r,inside,dot,mapStage]
  have hit : intersection (mapStage f a).p (mapStage f a).r
      (mapStage f a).u (mapStage f a).zeta ↔ intersection a.p a.r a.u a.zeta := by
    change f a.zeta = _ ↔ a.zeta = _
    rw [← inj a.zeta]
    simp only [mapStage,Stage.r,inside,dot,advance,map_add,map_mul,map_div₀,map_ofNat]
  have un : unitOut (mapStage f a) ↔ unitOut a := by
    unfold unitOut
    rw [← one (dot (out a) (out a) + a.Z*a.Z)]
    simp only [mapStage,out,advance,dot,map_add,map_mul,map_sub]
  have D : (mapStage f a).D = f a.D := by simp [Stage.D,mapStage,dot]
  have n : indexSq (mapStage f a) = f (indexSq a) := by simp [mapStage,indexSq,dot]
  unfold stageCore
  rw [den,hit,un,D,n]
  change f a.H ≠ 0 ∧ f a.Z ≠ 0 ∧ _ ∧ _ ∧ _ ∧ f a.d - f a.zeta ≠ 0 ∧ _ ∧ _ ∧ _ ↔ _
  rw [← map_sub,show f (indexSq a) - 1 = f (indexSq a - 1) by simp]
  simp only [nz]

variable [Algebra ℂ K]

theorem evaluated_core (ψ : (ChartPt → ℂ) →ₐ[ℂ] K) (s : ChartPt → StageInput)
    (h : ∀ t, (s t).Strict) (gt : ∀ t, 1 < (s t).n) : stageCore (evalStage ψ s) := by
  let ρ := realEval ψ
  have add (x y : ChartPt → ℝ) : ρ (fun t => x t + y t) = ρ x + ρ y := map_add ρ x y
  have sub (x y : ChartPt → ℝ) : ρ (fun t => x t - y t) = ρ x - ρ y := map_sub ρ x y
  have mul (x y : ChartPt → ℝ) : ρ (fun t => x t * y t) = ρ x * ρ y := map_mul ρ x y
  have div (x y : ChartPt → ℝ) : ρ (fun t => x t / y t) = ρ x / ρ y := by
    change ρ (x / y) = _
    rw [div_eq_mul_inv,map_mul,evalInv,div_eq_mul_inv]
  have three : ρ (fun _ => 3) = 3 := map_ofNat ρ 3
  have one : ρ (fun _ => 1) = 1 := map_one ρ
  have nd : ρ (fun t => (s t).den) ≠ 0 :=
    never_zero ψ _ (fun t => ((s t).denpos (h t)).ne')
  have hit : ρ (fun t => (s t).t) =
      ρ (fun t => dot (s t).u (advance (s t).p (3 + (s t).t) (s t).r)) :=
    congrArg ρ (funext fun t => (s t).intersection_eq (h t))
  have un : ρ (fun t => dot (s t).Q (s t).Q + (s t).Z*(s t).Z) = ρ (fun _ => 1) :=
    congrArg ρ (funext fun t => ((s t).snell (h t)).1)
  have ext : ρ (fun t => (s t).ell - (s t).t) ≠ 0 :=
    never_zero ψ _ (fun t => (h t).exterior.ne')
  have D : ρ (fun t => (s t).D) ≠ 0 := never_zero ψ _ (fun t => (s t).Dpos.ne')
  let N := fun t => (s t).H * (s t).H + dot (s t).q (s t).q
  have big (t : ChartPt) : 1 < N t := by
    dsimp only [N]
    rw [(s t).Hsquare (h t),sub_add_cancel]
    exact one_lt_mul_of_lt_of_le (gt t) (gt t).le
  have nn : ρ (fun t => (s t).H * (s t).H + dot (s t).q (s t).q) ≠ 0 :=
    never_zero ψ _ (fun t => (zero_lt_one.trans (big t)).ne')
  have ng : ρ (fun t => (s t).H * (s t).H + dot (s t).q (s t).q - 1) ≠ 0 :=
    never_zero ψ _ (fun t => (sub_pos.mpr (big t)).ne')
  simp only [StageInput.den,StageInput.r,StageInput.D,StageInput.Q,dot,inside,advance,
    add,sub,mul,div,three,one] at nd hit un ext D nn ng
  exact ⟨never_zero ψ (fun t => (s t).H) (fun t => ((s t).Hpos (h t)).ne'),
    never_zero ψ (fun t => (s t).Z) (fun t => (h t).forward.ne'),nd,hit,un,ext,D,nn,ng⟩

theorem embedded_stages {ψ : (ChartPt → ℂ) →ₐ[ℂ] K} {L : Type} [Field L]
    [Algebra (observations ψ) L] (f : (liftField ψ) →ₐ[observations ψ] L) (k : Fin 17) :
    StageFacts (liftTick f (lifted ψ k)).a ∧ StageFacts (liftTick f (lifted ψ k)).b ∧
    StageFacts (liftTick f (lifted ψ k)).c := by
  have cvt (a : Stage (liftField ψ)) (h : stageCore (mapStage (liftField ψ).val a)) :
      StageFacts (mapStage f a) := core_facts ((core_map_iff f a).mpr
        ((core_map_iff (liftField ψ).val a).mp h))
  refine ⟨cvt (lifted ψ k).a ?_,cvt (lifted ψ k).b ?_,cvt (lifted ψ k).c ?_⟩
  · exact evaluated_core ψ (fun t => (snap k t).one)
      (fun t => (t.property.1.strict k).v₁) (fun t => t.property.2 0)
  · exact evaluated_core ψ (fun t => (snap k t).two)
      (fun t => (t.property.1.strict k).v₂) (fun t => t.property.2 1)
  · exact evaluated_core ψ (fun t => (snap k t).three)
      (fun t => (t.property.1.strict k).v₃) (fun t => t.property.2 2)

#print axioms core_facts
#print axioms core_map_iff
#print axioms evaluated_core
#print axioms embedded_stages
end Wedge.Graph
