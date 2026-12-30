import TangentBasis
import TangentMinors

/-! A tangent vector based at one generic description can be
transported to every second description over the same screen data.
The inverse of the first minor determines its coordinates. -/
noncomputable section
namespace Wedge.Tangent
open Wedge.Specialization Wedge.Graph Wedge.NativeRank Wedge.Witness Wedge.AnalyticOptics
open Matrix
local notation "Diff" => Wedge.EulerExponents.Derivation
set_option maxHeartbeats 2200000
set_option maxRecDepth 5000
variable {K : Type} [Field K] [Algebra ℂ K] {ψ χ : ChartMap K}

def spot (ψ : ChartMap K) (i : Fin 34) := ψ (coord (.spot i))
def Together (ψ χ : ChartMap K) := ∀ i, spot ψ i = spot χ i

theorem Frame.read (b : Frame ψ) (j : Fin 18) (i : Fin 34) :
    (b.D j).D (spot ψ i) = J ψ i j := by
  exact b.real j (NativeRank.output i) (fun _ h => NativeRank.output_analytic h.1 i)

theorem Frame.combined (b : Frame ψ) (p : Fin 18 → K) (i : Fin 34) :
    (weighted b.D p).D (spot ψ i) = (J ψ *ᵥ p) i := by
  simp only [weighted,Frame.read,mulVec,dotProduct]

theorem Frame.fixed (b : Frame ψ) (p : Fin 18 → K) (z : ℂ) :
    (weighted b.D p).D (algebraMap ℂ K z) = 0 := by
  simp only [weighted,Frame.scalar,zero_mul,Finset.sum_const_zero]

theorem Together.small (e : Together ψ χ) (i : Fin 18) :
    Graph.measured ψ i = Graph.measured χ i := e (Fin.castLE (by decide : 18 ≤ 34) i)

def Matches (ψ : ChartMap K) (D E : Diff K) :=
  ∀ z : K, IsAlgebraic (hardware ψ) z → D.D z = E.D z


theorem match_on_basis (h : Specialization.Faithful χ) {D E : Diff K}
    (zero : ∀ z : ℂ, D.D (algebraMap ℂ K z) = E.D (algebraMap ℂ K z))
    (agree : ∀ i, D.D (Graph.measured χ i) = E.D (Graph.measured χ i)) :
    Matches χ D E := by
  have scalar (c : ℂ) : (diff D E).D (algebraMap ℂ K c) = 0 := sub_eq_zero.mpr (zero c)
  have kill (i : Fin 18) : (diff D E).D (Graph.measured χ i) = 0 := sub_eq_zero.mpr (agree i)
  intro z hz
  have a := exchange (r:=raw χ) (measuredIndependent (graph_support h))
    (fun i => graphAlg χ (first i)) hz
  exact sub_eq_zero.mp (fixed_alg (diff D E) (generated _ scalar kill) a)

theorem transport (h : Specialization.Faithful χ) (e : Together ψ χ)
    (b : Frame ψ) (c : Frame χ) (j : Fin 18) :
    ∃ p : Fin 18 → K, J ψ *ᵥ Pi.single j 1 = J χ *ᵥ p ∧
      Matches χ (b.D j) (weighted c.D p) := by
  obtain ⟨p,hp⟩ := (minors h).1 (fun i => (b.D j).D (Graph.measured ψ i))
  have m : Matches χ (b.D j) (weighted c.D p) := by
    apply match_on_basis h (fun z => (b.scalar j z).trans (c.fixed p z).symm)
    intro i
    rw [← e.small i,← hp,e.small i]
    exact (c.combined p (Fin.castLE (by decide : 18 ≤ 34) i)).symm
  refine ⟨p,?_,m⟩
  funext i
  have k := m (spot χ i) (graphAlg χ (.spot i))
  rw [c.combined,← e i,b.read] at k
  simpa [mulVec,dotProduct,Pi.single_apply] using k

theorem second_sheet (h : Specialization.Faithful χ) (e : Together ψ χ)
    (b : Frame ψ) (i j : Fin 18) (z : K) (hz : IsAlgebraic (hardware χ) z) :
    (b.D i).D ((b.D j).D z) = (b.D j).D ((b.D i).D z) := by
  have zero (c : ℂ) : (bracket (b.D i) (b.D j)).D (algebraMap ℂ K c) = 0 := by
    simp only [bracket,b.scalar,Wedge.EulerExponents.Derivation.zero,sub_self]
  have kill (k : Fin 18) : (bracket (b.D i) (b.D j)).D (Graph.measured χ k) = 0 := by
    rw [← e.small k]
    exact b.commute i j _ (chart_analytic (first k))
  have a := exchange (r:=raw χ) (measuredIndependent (graph_support h))
    (fun k => graphAlg χ (first k)) hz
  exact sub_eq_zero.mp (fixed_alg _ (generated _ zero kill) a)

#print axioms Frame.read
#print axioms match_on_basis
#print axioms transport
#print axioms second_sheet
end Wedge.Tangent
