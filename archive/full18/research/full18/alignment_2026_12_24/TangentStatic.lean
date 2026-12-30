import TangentFaces

/-! The incident beam, glass indices and axial distances are
unchanged by an initial phase variation. -/
noncomputable section
namespace Wedge.Tangent
open Wedge.Graph Wedge.NativeRank Wedge.Witness Wedge.AnalyticOptics Wedge.Terminal
open Wedge.Mixed Wedge.Angular Wedge.LastAxis Wedge.OpticalDescent
local notation "Diff" => Wedge.EulerExponents.Derivation
set_option maxHeartbeats 2000000
set_option maxRecDepth 6000
variable {K : Type} [Field K] [Algebra ℂ K] {ψ χ : ChartMap K}

theorem glass_sq (ψ : ChartMap K) (k : Fin 17) (i : Fin 3) :
    indexSq (stage (tickK ψ k) i) =
      realEval ψ (fun t => ((Record.unpack t.val).rotor i).glass *
        ((Record.unpack t.val).rotor i).glass) := by
  have h (t : ChartPt) : (snap k t).Strict := t.property.1.strict k
  fin_cases i
  · exact SensorLink.glass ψ (fun t => (snap k t).one) (fun t => (h t).v₁)
  · exact SensorLink.glass ψ (fun t => (snap k t).two) (fun t => (h t).v₂)
  · exact SensorLink.glass ψ (fun t => (snap k t).three) (fun t => (h t).v₃)

theorem Frame.index (c : Frame ψ) (k : Fin 17) (i j : Fin 3) :
    (c.D (NativeRank.phase j)).D (indexSq (stage (tickK ψ k) i)) = 0 := by
  rw [glass_sq]
  let f (x : Params) := ((Record.unpack x).rotor i).glass
  apply c.frozen _ (fun x => f x*f x)
  · intro x _
    exact ((Record.unpackAnalytic x).index i).mul ((Record.unpackAnalytic x).index i)
  intro x t
  have ne : Fin.castLE (by decide : 3 ≤ 18) i + 9 ≠ NativeRank.phase j := by
    revert i j
    decide
  simp only [f,Record.unpack,move_apply,if_neg ne,add_zero]

theorem Frame.axial (c : Frame ψ) (k : Fin 17) (i j : Fin 3) :
    (c.D (NativeRank.phase j)).D (stage (tickK ψ k) i).d = 0 := by
  have hold (m : Fin 18) (h : m ≠ NativeRank.phase j) :
      (c.D (NativeRank.phase j)).D (realEval ψ (fun x => x.val m)) = 0 := by
    apply c.frozen _ (fun y => y m)
    · intro x _
      exact (analyticAt_pi_iff (f:=fun l (z : Params) => z l) (e:=x) (𝕜:=ℝ)).mp analyticAt_id m
    intro x t
    simp only [move_apply,if_neg h,add_zero]
  have gap := hold 13 (by fin_cases j <;> decide)
  have dist := hold 12 (by fin_cases j <;> decide)
  fin_cases i
  · exact gap
  · exact gap
  · exact dist

theorem Frame.stationary (c : Frame ψ) (k : Fin 17) (j : Fin 3) :
    Static (c.D (NativeRank.phase j)) (tickK ψ k) := by
  let p (x : Params) := Record.entry (Record.unpack x)
  let q (x : Params) := Record.momentum (Record.unpack x)
  have a (x : Params) (hx : x ∈ allowed) :=
    Record.snapshotAnalytic (Record.unpackAnalytic x) hx.1.chart 0
  have eq (x : Params) (t : ℝ) :
      p (move x (NativeRank.phase j) t) = p x ∧ q (move x (NativeRank.phase j) t) = q x := by
    have ne : (14:Fin 18) ≠ NativeRank.phase j ∧ (15:Fin 18) ≠ NativeRank.phase j ∧
        (16:Fin 18) ≠ NativeRank.phase j ∧ (17:Fin 18) ≠ NativeRank.phase j := by
      revert j; decide
    simp only [p,q,Record.entry,Record.momentum,Record.lengthSq,Record.slope,
      Record.unpack,move_apply,if_neg ne.1,if_neg ne.2.1,if_neg ne.2.2.1,if_neg ne.2.2.2,
      add_zero,and_self]
  refine ⟨?_,?_,?_,?_,fun i => c.index k i j,fun i => c.axial k i j,fun i => c.norm k i j⟩
  · exact c.frozen _ (fun x => (p x).1)
      (fun x h => (analyticAt_fst (p:=p x) (𝕜:=ℝ)).comp (f:=p) (a x h).p)
      (fun x t => congrArg Prod.fst (eq x t).1)
  · exact c.frozen _ (fun x => (p x).2)
      (fun x h => (analyticAt_snd (p:=p x) (𝕜:=ℝ)).comp (f:=p) (a x h).p)
      (fun x t => congrArg Prod.snd (eq x t).1)
  · exact c.frozen _ (fun x => (q x).1)
      (fun x h => (analyticAt_fst (p:=q x) (𝕜:=ℝ)).comp (f:=q) (a x h).q)
      (fun x t => congrArg Prod.fst (eq x t).2)
  · exact c.frozen _ (fun x => (q x).2)
      (fun x h => (analyticAt_snd (p:=q x) (𝕜:=ℝ)).comp (f:=q) (a x h).q)
      (fun x t => congrArg Prod.snd (eq x t).2)

#print axioms glass_sq
#print axioms Frame.index
#print axioms Frame.axial
#print axioms Frame.stationary
end Wedge.Tangent
