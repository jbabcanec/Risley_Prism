import ArbitraryRank
import NineLocal

/-! Reuse of the certified 18-row minor as a derivative witness for the
pair-valued observations. -/
noncomputable section
namespace Wedge.Arbitrary
open Wedge.AnalyticOptics Wedge.AnalyticOptics.Record Wedge.Witness Wedge.NativeRank
set_option maxHeartbeats 1600000
set_option maxRecDepth 3500

def row (z : Fin 9 → Plane) (i : Fin 18) : ℝ :=
  let p := z ⟨i.val/2,by omega⟩
  if axis i.val then p.2 else p.1

theorem row_analytic (z : Fin 9 → Plane) : AnalyticAt ℝ row z := by
  apply AnalyticAt.pi (f := fun i y => row y i)
  intro i
  have a : AnalyticAt ℝ (fun y : Fin 9 → Plane => y ⟨i.val/2,by omega⟩) z :=
    (analyticAt_pi_iff (f := fun k (y : Fin 9 → Plane) => y k)).mp analyticAt_id _
  by_cases hz : axis i.val = true
  · simp only [row,hz,if_true]
    exact analyticAt_snd.comp a
  · simp only [row,if_neg hz]
    exact analyticAt_fst.comp a

theorem row_clock : row ∘ trace (clock20 9) = nine := by
  funext x i
  rfl

theorem rank_clock : RankWitness (clock20 9) := by
  obtain ⟨t,ht,f,m⟩ := (center_inside.and (center_factors.and both_real)).exists
  obtain ⟨C,eq⟩ := factor18 f.2.1 f.2.2
  have hx : center t ∈ openNine (clock20 9) := Wedge.Nine.subsetNine ht
  have one := Wedge.Nine.nine_injective hx.1 C (by rw [eq] at m; exact m.2)
  rw [← row_clock, fderiv_comp _ (row_analytic _).differentiableAt
    ((finiteChart _).2 _ hx.1).differentiableAt] at one
  refine ⟨center t,hx,?_⟩
  intro u v e
  exact one (congrArg (fderiv ℝ row (trace (clock20 9) (center t))) e)

#print axioms row_clock
#print axioms rank_clock
end Wedge.Arbitrary
