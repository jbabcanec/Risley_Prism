import SeriesScalar
import SeriesResponse
import SeriesLinear

/-! Both angular components of the actual second wedge coefficient.
All 18 scaled speed coefficients are evaluated in real arithmetic.
The remainder is continuous at zero. -/
noncomputable section
open Filter Topology
namespace Wedge.Fold.Physical
open Wedge.AnalyticOptics SeriesCheck
set_option maxHeartbeats 2400000
set_option maxRecDepth 5000

theorem prediction_series (t : ℝ) (x : Coord) :
    ∃ R : ℝ → Plane, ContinuousAt R 0 ∧ ∀ᶠ z in 𝓝 (0:ℝ),
      limitMap z x = (∑ i ∈ Finset.range 9, z^i • predictPlane t x i) + z^9 • R z := by
  obtain ⟨X,a,u⟩ := side_series t x colX wx ax awx (fun i => i) linearX wx_term
  obtain ⟨Y,b,v⟩ := side_series t x colY wy ay awy (fun i => i+9) linearY wy_term
  refine ⟨fun z => (X z,Y z),a.prodMk b,?_⟩
  have fst {ι : Type} (s : Finset ι) (g : ι → Plane) :
      (∑ i ∈ s, g i).1 = ∑ i ∈ s, (g i).1 :=
    map_sum (ContinuousLinearMap.fst ℝ ℝ ℝ) g s
  have snd {ι : Type} (s : Finset ι) (g : ι → Plane) :
      (∑ i ∈ s, g i).2 = ∑ i ∈ s, (g i).2 :=
    map_sum (ContinuousLinearMap.snd ℝ ℝ ℝ) g s
  filter_upwards [u,v] with z l r
  unfold limitMap
  rw [plain_eq]
  apply Prod.ext
  · simp only [Prod.fst_sub,Prod.fst_add,fst,Prod.smul_fst,smul_eq_mul]
    exact l
  · simp only [Prod.snd_sub,Prod.snd_add,snd,Prod.smul_snd,smul_eq_mul]
    exact r

#print axioms prediction_series
end Wedge.Fold.Physical
