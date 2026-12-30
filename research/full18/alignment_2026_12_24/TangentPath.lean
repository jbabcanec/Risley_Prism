import TangentBasis
import MixedAction
import SensorLink

/-! Evaluation of partial derivatives on actual scanner paths.
All optical data in this file use the direct coupled Snell chart. -/
noncomputable section
namespace Wedge.Tangent
open Wedge.Graph Wedge.NativeRank Wedge.Witness Wedge.AnalyticOptics Wedge.Terminal
open Wedge.Mixed Wedge.Angular
local notation "Diff" => Wedge.EulerExponents.Derivation
set_option maxHeartbeats 2000000
set_option maxRecDepth 5400
variable {K : Type} [Field K] [Algebra ℂ K] {ψ : ChartMap K}

def move (x : Params) (j : Fin 18) (t : ℝ) : Params := x + t • Pi.single j 1

theorem move_apply (x : Params) (j k : Fin 18) (t : ℝ) :
    move x j t k = x k + (if k = j then t else 0) := by
  simp [move,Pi.single_apply]

theorem Frame.path (b : Frame ψ) (j : Fin 18) (f g : Params → ℝ)
    (a : AnalyticOnNhd ℝ f allowed)
    (v : ∀ x ∈ allowed, HasDerivAt (fun t => f (move x j t)) (g x) 0) :
    (b.D j).D (realEval ψ (fun t => f t.val)) = realEval ψ (fun t => g t.val) := by
  rw [b.real j f a]
  apply congrArg (realEval ψ)
  funext x
  have d : HasDerivAt (move x.val j) (Pi.single j 1) 0 := by
    simpa only [id_eq,one_smul] using!
      (((hasDerivAt_id (0:ℝ)).smul_const (Pi.single j (1:ℝ) : Params)).const_add x.val)
  have m : move x.val j 0 = x.val := by simp [move]
  have u := ((a _ x.property).differentiableAt.hasFDerivAt.comp_hasDerivAt_of_eq 0 d m.symm)
  exact u.unique (v _ x.property)

theorem Frame.frozen (b : Frame ψ) (j : Fin 18) (f : Params → ℝ)
    (a : AnalyticOnNhd ℝ f allowed)
    (v : ∀ x t, f (move x j t) = f x) :
    (b.D j).D (realEval ψ (fun t => f t.val)) = 0 := by
  refine (b.path j f (fun _ => 0) a ?_).trans (map_zero _)
  intro x _
  simp only [v]
  exact hasDerivAt_const _ _

theorem phase_away (j i : Fin 3) :
    (Fin.castLE (by decide : 3 ≤ 18) i + 3) ≠ NativeRank.phase j ∧
    (Fin.castLE (by decide : 3 ≤ 18) i) ≠ NativeRank.phase j ∧
    ((Fin.castLE (by decide : 3 ≤ 18) i + 6) = NativeRank.phase j ↔ i = j) := by
  revert j i
  decide

def u (i : Fin 3) (t : ℝ) (x : Params) := Record.face ((Record.unpack x).rotor i) t

theorem uAt (i : Fin 3) (t : ℝ) : AnalyticOnNhd ℝ (u i t) allowed := by
  intro x hx
  have h := Record.snapshotAnalytic (Record.unpackAnalytic x) hx.1.chart t
  fin_cases i
  · exact h.u₁
  · exact h.u₂
  · exact h.u₃

theorem face_shift (j i : Fin 3) (t : ℝ) (x : Params) (s : ℝ) :
    u i t (move x (NativeRank.phase j) s) =
     let r := (Record.unpack x).rotor i
     let w := Record.angle r t + (if i = j then s else 0)
     (Real.tan r.wedge * Real.cos w,Real.tan r.wedge * Real.sin w) := by
  obtain ⟨m,n,e⟩ := phase_away j i
  simp only [u,Record.face,Record.angle,Record.unpack,move_apply,if_neg m,if_neg n,
    e,add_zero,add_assoc]

theorem stage_u (ψ : ChartMap K) (k : Fin 17) (i : Fin 3) :
    (stage (tickK ψ k) i).u =
    (realEval ψ (fun x => (u i (Record.clock20 17 k) x.val).1),
     realEval ψ (fun x => (u i (Record.clock20 17 k) x.val).2)) := by
  fin_cases i <;> rfl

#print axioms Frame.path
#print axioms Frame.frozen
#print axioms face_shift
#print axioms stage_u
end Wedge.Tangent
