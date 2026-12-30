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

open IntermediateField Wedge.Flow

theorem transport_alg (F : Subfield K) (h : ∀ c : ℂ, algebraMap ℂ K c ∈ F)
    {ι : Type} {s : ι → K} (hs : ∀ i, IsAlgebraic F (s i))
    {z : K} (hz : IsAlgebraic (adjoin ℂ (Set.range s)) z) : IsAlgebraic F z := by
  let E := algebraicClosure F K
  let S : IntermediateField ℂ K := { E.toSubfield with
    algebraMap_mem' := fun c => E.algebraMap_mem ⟨algebraMap ℂ K c,h c⟩ }
  have le : Algebra.adjoin ℂ (Set.range s) ≤ S.toSubalgebra := by
    apply Algebra.adjoin_le
    rintro _ ⟨i,rfl⟩
    exact mem_algebraicClosure_iff.mpr (hs i)
  have e := IsAlgebraic.tower_top_of_subalgebra_le le (isAlgebraic_adjoin_iff.mp hz)
  change IsAlgebraic E z at e
  exact e.restrictScalars F

def axis (b : Frame ψ) (j : Fin 3) := scaled (-imag K) (b.D (NativeRank.phase j))

def orbit (b : Frame ψ) (j : Fin 3) : Subfield K :=
  ((constantsOf (axis b j))⟮raw ψ (NativeRank.phase j)⟯).toSubfield

theorem axis_scalar (b : Frame ψ) (j : Fin 3) (c : ℂ) :
    algebraMap ℂ K c ∈ orbit b j := by
  have k : algebraMap ℂ K c ∈ constantsOf (axis b j) := by
    change -imag K * (b.D (NativeRank.phase j)).D _ = 0
    rw [b.scalar,mul_zero]
  exact (adjoin (constantsOf (axis b j)) {raw ψ (NativeRank.phase j)}).algebraMap_mem ⟨_,k⟩

theorem orbit_alg (b : Frame ψ) (j : Fin 3) {z : K} (a : IsAlgebraic (hardware ψ) z) :
    IsAlgebraic (orbit b j) z := by
  apply transport_alg _ (axis_scalar b j) (s:=raw ψ) _ a
  intro i
  have hi : raw ψ i ∈ orbit b j := by
    by_cases e : i = NativeRank.phase j
    · subst i
      exact mem_adjoin_simple_self (constantsOf (axis b j)) (raw ψ (NativeRank.phase j))
    have k : raw ψ i ∈ constantsOf (axis b j) := by
      change -imag K * (b.D (NativeRank.phase j)).D _ = 0
      rw [b.raw_fixed _ _ (by rw [← phase_index j]; exact index_inj.ne e),mul_zero]
    exact (adjoin (constantsOf (axis b j)) {raw ψ (NativeRank.phase j)}).algebraMap_mem ⟨_,k⟩
  exact isAlgebraic_algebraMap (R:=↥(orbit b j)) (A:=K) ⟨_,hi⟩

theorem rival_alg (b : Frame ψ) (j : Fin 3) (h : Specialization.Faithful χ)
    (e : Together ψ χ) {z : K} (a : IsAlgebraic (hardware χ) z) :
    IsAlgebraic (orbit b j) z := by
  have hz := exchange (r:=raw χ) (measuredIndependent (Specialization.graph_support h))
    (fun i => graphAlg χ (first i)) a
  exact transport_alg _ (axis_scalar b j) (fun i => by
    rw [← e.small i]; exact orbit_alg b j (graphAlg ψ (first i))) hz

#print axioms transport_alg
#print axioms orbit_alg
#print axioms rival_alg
end Wedge.Tangent
