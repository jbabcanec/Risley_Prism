import PhysicalFoldTarget
noncomputable section
open Filter Topology
namespace Wedge.Fold.Physical
open Wedge.AnalyticOptics
set_option maxHeartbeats 1400000

def polyRem (C : ℕ → Plane) (R : ℝ → Plane) (n : ℕ) (z : ℝ) : Plane :=
  (∑ i ∈ Finset.range n, z^i • C i) + z^n • R z

theorem poly_succ (C : ℕ → Plane) (R : ℝ → Plane) (n : ℕ) (z : ℝ) :
    polyRem C R (n+1) z = C 0 + z • polyRem (fun i => C (i+1)) R n z := by
  unfold polyRem
  rw [Finset.sum_range_succ',pow_zero,one_smul,smul_add,Finset.smul_sum,smul_smul]
  simp only [smul_smul,← pow_succ']
  abel

theorem poly_cont (C : ℕ → Plane) (n : ℕ) {R : ℝ → Plane} (r : ContinuousAt R 0) :
    ContinuousAt (polyRem C R n) 0 := by
  unfold polyRem
  fun_prop

theorem poly_unique {n : ℕ} {C D : ℕ → Plane} {R S : ℝ → Plane} (r : ContinuousAt R 0)
    (s : ContinuousAt S 0) (h : polyRem C R n =ᶠ[𝓝[≠] (0:ℝ)] polyRem D S n) :
    ∀ i < n, C i = D i := by
  induction n generalizing C D with
  | zero => simp
  | succ n ih =>
    have agree : polyRem C R (n+1) 0 = polyRem D S (n+1) 0 :=
      tendsto_nhds_unique_of_eventuallyEq
        ((poly_cont C _ r).tendsto.mono_left nhdsWithin_le_nhds)
        ((poly_cont D _ s).tendsto.mono_left nhdsWithin_le_nhds) h
    have eq : C 0 = D 0 := by simpa only [poly_succ,zero_smul,add_zero] using agree
    have t : polyRem (fun i => C (i+1)) R n =ᶠ[𝓝[≠] (0:ℝ)] polyRem (fun i => D (i+1)) S n := by
      filter_upwards [h,self_mem_nhdsWithin] with z hz nz
      rw [poly_succ,poly_succ,eq,add_right_inj] at hz
      have m := congrArg (fun v : Plane => z⁻¹ • v) hz
      simpa only [inv_smul_smul₀ (show z ≠ 0 from nz)] using m
    rintro (_|i) hi
    · exact eq
    · exact ih t i (by omega)

def Predicts (t : ℝ) : Prop := ∀ x : Coord, ∃ R : ℝ → Plane, ContinuousAt R 0 ∧
  ∀ᶠ z in 𝓝 (0:ℝ), limitMap z x =
    (∑ i ∈ Finset.range 9, z^i • predictPlane t x i) + z^9 • R z

#print axioms poly_succ
#print axioms poly_unique
end Wedge.Fold.Physical
