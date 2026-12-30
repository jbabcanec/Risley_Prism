import TangentKernel
import TangentMinors

/-! The tick action in the generic field is independent of the
particular embedding of the chart. -/
noncomputable section
namespace Wedge.Tangent
open Wedge.Graph Wedge.NativeRank Wedge.Witness Matrix
variable {K : Type} [Field K] [Algebra ℂ K]
set_option maxHeartbeats 1600000

def factor (K : Type) [Field K] [Algebra ℂ K] : K :=
  algebraMap ℂ K ((2*Real.pi/20 : ℝ) : ℂ)
def timeOp (K : Type) [Field K] : Matrix (Fin 34) (Fin 34) K :=
  diagonal (fun i => ((i.val/2 : ℕ) : K))

theorem factor_ne : factor K ≠ 0 :=
  (map_ne_zero_iff _ (algebraMap ℂ K).injective).mpr
    (Complex.ofReal_ne_zero.mpr (by positivity))

theorem time_mul (ψ : ChartMap K) (i : Fin 34) (j : Fin 18) :
    (timeOp K * J ψ) i j =
    realEval ψ (fun x => (ticks * jacobian x.val) i j) := by
  have eq : (fun x : ChartPt => (ticks * jacobian x.val) i j) =
      ((i.val/2:ℕ) : ChartPt → ℝ) * (fun x => jacobian x.val i j) := by
    funext x
    simp only [ticks_apply,Pi.mul_apply,Pi.natCast_apply]
  rw [eq,map_mul,map_natCast,timeOp,diagonal_mul]
  rfl

theorem law (ψ : ChartMap K) : Tangent.ClockLaw (J ψ) (timeOp K) (factor K) := by
  intro i j
  have e : (fun x : ChartPt => jacobian x.val i (speed j)) =
      (fun _ : ChartPt => 2*Real.pi/20) * (fun x => (ticks * jacobian x.val) i (phase j)) := by
    funext x
    exact clock_law x.property.1 i j
  change realEval ψ (fun x => jacobian x.val i (speed j)) = _
  have const : realEval ψ (fun _ => 2*Real.pi/20) = factor K :=
    ψ.commutes ((2*Real.pi/20 : ℝ) : ℂ)
  rw [e,map_mul,const,time_mul]

theorem field_rank {ψ : ChartMap K} (h : Specialization.Faithful ψ) :
    33 ≤ (fromCols (J ψ) (timeOp K * J ψ)).rank := by
  have e : fromCols (J ψ) (timeOp K * J ψ) = pairJ ψ := by
    ext i j
    cases j with
    | inl j => rfl
    | inr j =>
      rw [fromCols_apply_inr,time_mul]
      rfl
  rw [e]
  exact (minors h).2

theorem match_columns {ψ χ : ChartMap K} (h : Specialization.Faithful χ)
    {u v : Fin 18 → K} {j : Fin 3}
    (hs : J ψ *ᵥ Pi.single (speed j) 1 = J χ *ᵥ u)
    (hp : J ψ *ᵥ Pi.single (phase j) 1 = J χ *ᵥ v) :
    ∃ p : Fin 3 → K, u = push K speed p ∧ v = push K phase p := by
  apply (characterize (law χ) factor_ne (field_rank h) u v).mp
  rw [← hs, ← mulVec_mulVec, ← hp, mulVec_mulVec]
  funext i
  simpa [mulVec,dotProduct,Pi.single_apply] using law ψ i j

#print axioms law
#print axioms field_rank
#print axioms match_columns
end Wedge.Tangent
