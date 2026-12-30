import TimesTameTable

/-! The ten-position record set has full Hausdorff dimension. A
small perturbation of flat plates supplies interior true scanners
for any finite schedule and every positive rate cap. -/
noncomputable section
namespace Wedge.Tame
open Set Filter Topology TopologicalSpace Wedge.AnalyticOptics Wedge.AnalyticOptics.Record
open Wedge.Tenth Wedge.Arbitrary Wedge.Fold Wedge.GlobalReduction
set_option maxHeartbeats 2200000
set_option maxRecDepth 5000
variable {τ : Times} {P : Set Parameters}

open Wedge.Publication Wedge.Dimension Wedge.Specialization
variable {B : ℝ} {I : Set ℝ} {t : ℝ}
open Wedge.Sampling

theorem flat_domain {m : ℕ} (σ : Fin m → ℝ) : examplePath 0 ∈ domain σ := by
  have h := (example_allowed 20).1
  refine ⟨h.chart,fun i => ?_⟩
  have z (j : Fin 3) : ((unpack (examplePath 0)).rotor j).wedge = 0 := by
    fin_cases j <;> rfl
  have same : snapshot (unpack (examplePath 0)) (σ i) =
      snapshot (unpack (examplePath 0)) (clock 20 17 0) := by
    simp only [snapshot,face,z,Real.tan_zero,zero_mul]
  rw [same]
  exact h.strict 0

theorem box_interior (hB : 0 < B) {m : ℕ} (σ : Fin m → ℝ) :
    ∃ x ∈ interior (box B ∩ domain σ), ∀ i, 1 < ((unpack x).rotor i).glass := by
  let r := min B (Real.pi/10)
  have rp : 0 < r := lt_min hB (by positivity)
  have c : Continuous examplePath := by
    apply continuous_pi
    intro j
    by_cases h : j.val < 9
    · simp only [examplePath,if_pos h]; exact continuous_id
    · simp only [examplePath,if_neg h]; exact continuous_const
  have good : ∀ᶠ t in 𝓝[>] (0:ℝ), examplePath t ∈ domain σ :=
    c.continuousWithinAt.eventually ((finiteChart _).1.eventually_mem (flat_domain σ))
  have interval : ∀ᶠ t in 𝓝[>] (0:ℝ), 0 < t ∧ t < r := by
    filter_upwards [self_mem_nhdsWithin,
      mem_nhdsWithin_of_mem_nhds (isOpen_Iio.mem_nhds rp)] with t p h
    exact ⟨p,h⟩
  obtain ⟨v,hv,pt,lt⟩ := (good.and interval).exists
  obtain ⟨st,at'⟩ := lt_min_iff.mp lt
  let s := 40*B/7
  have eq : 7*s/40 = B := by unfold s; ring
  have sub : core s ⊆ box B := by
    rintro y ⟨sy,wy,py,gy,dy,ky,ay,by',ey,fy⟩
    rw [eq] at sy
    exact ⟨fun i => (sy i).le,fun i => ⟨(wy i).1.le,(wy i).2.le⟩,
      fun i => ⟨(py i).1.le,(py i).2⟩,fun i => ⟨(gy i).1.le,(gy i).2.le⟩,
      ⟨dy.1.le,dy.2.le⟩,⟨ky.1.le,ky.2.le⟩,ay.le,by'.le,ey.le,fy.le⟩
  have k : examplePath v ∈ core s := by
    refine ⟨?_,?_,?_,?_,?_⟩
    · intro i
      rw [eq]
      fin_cases i <;> exact (abs_of_pos pt).trans_lt st
    · intro i
      fin_cases i <;> exact ⟨pt,at'⟩
    · have pp : v < 2*Real.pi := by linarith [Real.pi_pos]
      intro i
      fin_cases i <;> exact ⟨pt,pp⟩
    · intro i
      fin_cases i <;> change (1:ℝ) < 3/2 ∧ (3:ℝ)/2 < 9/5 <;> norm_num
    · norm_num [examplePath]
      all_goals positivity
  exact ⟨examplePath v,interior_maximal (show core s ∩ domain σ ⊆ box B ∩ domain σ from fun _ m => ⟨sub m.1,m.2⟩)
    ((core_open s).inter (finiteChart _).1) ⟨k,hv⟩,fun i => (k.2.2.2.1 i).1⟩

def firstNine (Y : Fin 10 → Plane) : Parameters :=
  coord (fun i => Y (Fin.castLE (by decide : 9 ≤ 10) i))

theorem firstNine_analytic (Y : Fin 10 → Plane) : AnalyticAt ℝ firstNine Y := by
  have a : ∀ i, AnalyticAt ℝ (fun Z : Fin 10 → Plane => Z i) Y :=
    (analyticAt_pi_iff (f := fun i (Z : Fin 10 → Plane) => Z i)).mp analyticAt_id
  have b : AnalyticAt ℝ (fun Z : Fin 10 → Plane =>
      fun i => Z (Fin.castLE (by decide : 9 ≤ 10) i)) Y :=
    AnalyticAt.pi (f := fun i (Z : Fin 10 → Plane) => Z (Fin.castLE (by decide : 9 ≤ 10) i))
      (fun _ => a _)
  exact (coord.toContinuousLinearMap.analyticAt _).comp b

theorem ten_records (w : RankWitness τ) (hB : 0 < B) (t : ℝ) :
    dimH (trace (tenth τ t) '' (box B ∩ domain (tenth τ t))) = 18 := by
  let S := box B ∩ domain (tenth τ t)
  obtain ⟨x,hx,idx⟩ := box_interior hB (tenth τ t)
  have h : x ∈ openNine τ := ⟨(first_part (interior_subset hx).2).1,idx⟩
  obtain ⟨z,hz,reg⟩ := mem_closure_iff.mp ((regular_nine w).2 h) _ isOpen_interior hx
  have e : dimH (flattened τ '' S) = 18 :=
    regular_image (mem_interior_iff_mem_nhds.mp hz) (flatAnalytic _ z reg.1.1) reg.2
  have lower : dimH (firstNine '' (trace (tenth τ t) '' S)) ≤
      dimH (trace (tenth τ t) '' S) := analytic_image (fun Y _ => firstNine_analytic Y)
  have eq : (fun x => firstNine (trace (tenth τ t) x)) = flattened τ := by
    funext y
    apply congrArg coord
    funext i
    change posn y (tenth τ t (Fin.castLE (by decide : 9 ≤ 10) i)) = posn y (τ i)
    simp only [tenth,Fin.val_castLE,dif_pos i.isLt,Fin.eta]
  rw [image_image,eq,e] at lower
  apply le_antisymm _ lower
  apply (record_image (τ := tenth τ t) (S := S) (fun _ h => h.2)).trans
  rw [Real.dimH_of_nonempty_interior (show (interior S).Nonempty from ⟨x,hx⟩)]
  norm_num [Parameters]

#print axioms flat_domain
#print axioms box_interior
#print axioms firstNine_analytic
#print axioms ten_records
end Wedge.Tame
