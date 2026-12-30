import TangentRaw
import TangentCommon
noncomputable section
namespace Wedge.Tangent
open Wedge.Graph Wedge.NativeRank Wedge.Witness Wedge.AnalyticOptics Wedge.Terminal
open Wedge.Mixed Wedge.Angular Wedge.LastAxis Wedge.OpticalDescent
local notation "Diff" => Wedge.EulerExponents.Derivation
set_option maxHeartbeats 2000000
set_option maxRecDepth 6000
variable {K : Type} [Field K] [Algebra ℂ K] {ψ χ : ChartMap K}

theorem speed_index (i : Fin 3) : index (speed i) = speed i := by revert i; decide

theorem Frame.speed_alg (c : Frame χ) (i : Fin 3) :
    IsAlgebraic (hardware χ) ((c.D (speed i)).D (raw χ (speed i))) := by
  let l : Fin 11 := ⟨i.val,by omega⟩
  let t : ℝ := 2*Real.pi/20
  let f (x : Params) := Real.sin (turnAngle l x)
  have ind : turnIndex l = speed i := by
    simp only [turnIndex,l,dif_pos (show i.val < 9 by omega),speed]
  have eq : raw χ (speed i) = realEval χ (fun x => f x.val) := by
    unfold raw seed
    rw [dif_pos (show (speed i).val < 11 by change i.val < 11; omega)]
    rfl
  have an : AnalyticOnNhd ℝ f allowed := by
    intro x _
    have a := (analyticAt_pi_iff (f:=fun j (z : Params) => z j) (e:=x) (𝕜:=ℝ)).mp
      analyticAt_id (turnIndex l)
    exact Real.analyticAt_sin.comp (f:=turnAngle l) (analyticAt_const.mul a)
  rw [eq,c.path _ f (fun x => Real.cos (turnAngle l x) * t) an,
    show (fun x : ChartPt => Real.cos (turnAngle l x.val) * t) =
      (fun x : ChartPt => Real.cos (turnAngle l x.val)) * (fun _ => t) from rfl,map_mul]
  · exact (graphAlg χ (.turn l false)).mul (Graph.scalar χ t)
  intro x _
  simp only [f,turnAngle,ind,if_pos (show l.val < 3 from i.isLt),move_apply]
  simpa [t] using (((hasDerivAt_id' (0:ℝ)).const_add (x (speed i))).const_mul t).sin

variable {b : Frame ψ} {c : Frame χ} {j : Fin 3} {p : Fin 3 → K}

theorem Common.constant [CharZero K] (m : Common b c j p)
    (h : Specialization.Faithful χ) (e : Together ψ χ) (i : Fin 3) :
    (b.D (NativeRank.phase j)).D (p i) = 0 := by
  let r := raw χ (speed i)
  let v := (c.D (speed i)).D r
  have hr : IsAlgebraic (hardware χ) r := graphAlg χ (seed (speed i))
  have fr (k : Fin 3) : (c.D (NativeRank.phase k)).D r = 0 :=
    c.raw_fixed _ _ (by rw [speed_index]; exact (phase_away k i).2.1)
  have fv : (b.D (NativeRank.phase j)).D v = 0 := by
    apply m.fixed (c.speed_alg i)
    intro k
    have g : (c.D (NativeRank.phase k)).D v = (c.D (speed i)).D ((c.D (NativeRank.phase k)).D r) :=
      sub_eq_zero.mp (c.commute _ _ _ (Specialization.chart_analytic (seed (speed i))))
    rw [g,fr,(c.D _).zero]
  have q : (b.D (speed j)).D r = v * p i := by
    rw [m.Q r hr,on_push,Finset.sum_eq_single i]
    · intro k _ n
      have nk : index (speed i) ≠ speed k := by
        rw [speed_index]
        exact fun a => n (Fin.ext (congrArg (@Fin.val 18) a.symm))
      exact (congrArg (· * p k) (c.raw_fixed _ _ nk)).trans (zero_mul _)
    simp
  have nv : v ≠ 0 := by
    have a := c.raw_motion h (speed i)
    rw [speed_index] at a
    exact a
  have a := second_sheet h e b (NativeRank.phase j) (speed j) r hr
  rw [q,m.fixed hr fr,(b.D _).zero,(b.D _).mul,fv,zero_mul,zero_add] at a
  exact (mul_eq_zero.mp a).resolve_left nv

#print axioms Frame.speed_alg
#print axioms Common.constant
end Wedge.Tangent
