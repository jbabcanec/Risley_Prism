import SeriesSpin
import SeriesRemainder
noncomputable section
open Filter Topology Real
namespace Wedge.Fold.Physical.SeriesCheck
open Wedge.AnalyticOptics Wedge.Minor
set_option maxHeartbeats 3000000
set_option maxRecDepth 6000

theorem finite_analytic {ι : Type} [Fintype ι] {f : ι → ℝ → ℝ}
    (a : ∀ i, AnalyticAt ℝ (f i) 0) :
    AnalyticAt ℝ (fun z => ∑ i, f i z) 0 := by
  classical
  suffices ∀ s : Finset ι, AnalyticAt ℝ (fun z => ∑ i ∈ s, f i z) 0 from this _
  intro s
  induction s using Finset.induction_on with
  | empty => simp only [Finset.sum_empty]; exact analyticAt_const
  | @insert i t n ih =>
    simp only [Finset.sum_insert n]
    exact (a i).add ih

theorem negate (n : ℕ) {f : ℝ → ℝ} (a : AnalyticAt ℝ f 0) :
    term (fun z => -f z) n = -term f n := by simpa using times n a (-1)

theorem delayed (n : ℕ) {f : ℝ → ℝ} (a : AnalyticAt ℝ f 0) :
    term (fun z => z * f z) n = if n = 0 then 0 else term f (n-1) := by
  cases n
  · simp
  · simp only [shift _ a,Nat.succ_ne_zero,if_false,Nat.succ_sub_one]

def colX (z : ℝ) : Fin 11 → ℝ :=
  ![1,0,co 0 z,co 1 z,co 2 z,-si 0 z,-si 1 z,-si 2 z,
    -(z*secondW 0 z),-(z*secondW 1 z),-(z*secondW 2 z)]

def colY (z : ℝ) : Fin 11 → ℝ :=
  ![0,1,si 0 z,si 1 z,si 2 z,co 0 z,co 1 z,co 2 z,
    z*firstW 0 z,z*firstW 1 z,z*firstW 2 z]

theorem ax (j : Fin 11) : AnalyticAt ℝ (fun z => colX z j) 0 := by
  fin_cases j
  · exact analyticAt_const
  · exact analyticAt_const
  · exact aco 0
  · exact aco 1
  · exact aco 2
  · exact (asi 0).neg
  · exact (asi 1).neg
  · exact (asi 2).neg
  · exact (analyticAt_id.mul (asnd 0)).neg
  · exact (analyticAt_id.mul (asnd 1)).neg
  · exact (analyticAt_id.mul (asnd 2)).neg

theorem ay (j : Fin 11) : AnalyticAt ℝ (fun z => colY z j) 0 := by
  fin_cases j
  · exact analyticAt_const
  · exact analyticAt_const
  · exact asi 0
  · exact asi 1
  · exact asi 2
  · exact aco 0
  · exact aco 1
  · exact aco 2
  · exact analyticAt_id.mul (af 0)
  · exact analyticAt_id.mul (af 1)
  · exact analyticAt_id.mul (af 2)

def plain (f : ℝ → Fin 11 → ℝ) (x : Coord) (z : ℝ) :=
  ∑ j : Fin 11, x (Fin.castLE (by decide : 11 ≤ 18) j) * f z j

theorem plain_eq (z : ℝ) (x : Coord) :
    beta x + ∑ i : Fin 3, motion z x i = (plain colX x z,plain colY x z) := by
  ext <;> simp [plain,Fin.sum_univ_succ,colX,colY,motion,alpha,beta,rot,quarter,
    idx,co,si,firstW,secondW] <;> ring

#print axioms finite_analytic
#print axioms delayed
#print axioms ax
#print axioms ay
#print axioms plain_eq
end Wedge.Fold.Physical.SeriesCheck
