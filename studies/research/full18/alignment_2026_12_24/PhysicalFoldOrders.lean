import PhysicalFoldSplit
noncomputable section
open Filter Topology Set Matrix
namespace Wedge.Fold.Physical
open Wedge.AnalyticOptics
set_option maxHeartbeats 1400000

variable {t : ℝ} {f : Full → Plane}

def SpeedSeries (t : ℝ) (f : Full → Plane) (n : ℕ)
    (C : ℕ → Full → Plane) (R : Full → Plane) : Prop :=
  (∀ i, AnalyticAt ℝ (C i) (center t)) ∧ AnalyticAt ℝ R (center t) ∧
  (∀ i τ w, C i (rescale τ w) = C i w) ∧
  (∀ᶠ w in 𝓝 (center t), f w =
    (∑ i ∈ Finset.range n, w.1.1^i • C i w) + w.1.1^n • R w)

/-- Taylor division in the angular scale. The coefficients retain
analytic dependence on the wedge scale and all eighteen variables. -/
theorem speed_series (h : AnalyticAt ℝ f (center t)) (n : ℕ) :
    ∃ C R, SpeedSeries t f n C R := by
  induction n with
  | zero =>
    exact ⟨fun _ _ => 0,f,fun _ => analyticAt_const,h,fun _ _ _ => rfl,
      Filter.Eventually.of_forall fun _ => by simp⟩
  | succ n ih =>
    obtain ⟨C,R,ac,ar,fix,eq⟩ := ih
    obtain ⟨g,ag,fac⟩ := split_speed ar
    let D := fun i : ℕ => if i = n then R ∘ eraseS else C i
    refine ⟨D,g,?_,ag,?_,?_⟩
    · intro i
      unfold D
      split_ifs
      · have hr : AnalyticAt ℝ R (eraseS (center t)) := ar
        exact hr.comp (eraseS.analyticAt _)
      · exact ac i
    · intro i τ w
      unfold D
      split_ifs
      · rfl
      · exact fix i τ w
    · filter_upwards [eq,fac] with w he hf
      have same : (∑ i ∈ Finset.range n, w.1.1^i • D i w) =
          ∑ i ∈ Finset.range n, w.1.1^i • C i w := by
        refine Finset.sum_congr rfl ?_
        intro i hi
        simp only [D,if_neg (Finset.mem_range.mp hi).ne]
      have add : R w = R (eraseS w) + w.1.1 • g w := by rw [← hf]; abel
      have last : D n w = R (eraseS w) := by simp [D]
      rw [he,Finset.sum_range_succ,same,last,add,smul_add,pow_succ,smul_smul,add_assoc]

def assemble (C : ℕ → Full → Plane) (w : Full) : Coord := fun j =>
  if j.val < 9 then (C j.val w).1 else (C (j.val-9) w).2

theorem assemble_analytic {C : ℕ → Full → Plane}
    (h : ∀ i, AnalyticAt ℝ (C i) (center t)) : AnalyticAt ℝ (assemble C) (center t) := by
  apply AnalyticAt.pi (f := fun i w => assemble C w i)
  intro i
  unfold assemble
  split_ifs
  · exact analyticAt_fst.comp (h i.val)
  · exact analyticAt_snd.comp (h (i.val-9))

theorem assemble_output (C : ℕ → Full → Plane) (w : Full) :
    outputLinear unitTime w.1.1 w.1.2 (assemble C w) 0 =
      w.1.2^2 • (∑ i ∈ Finset.range 9, w.1.1^i • C i w) := by
  have a (i : Fin 9) : xv (assemble C w) i = (C i.val w).1 := by
    simp [xv,assemble,i.isLt]
  have b (i : Fin 9) : yv (assemble C w) i = (C i.val w).2 := by
    simp [yv,assemble]
  have fst (x : Fin 9 → Plane) : (∑ i, x i).1 = ∑ i, (x i).1 :=
    map_sum (ContinuousLinearMap.fst ℝ ℝ ℝ) x Finset.univ
  have snd (x : Fin 9 → Plane) : (∑ i, x i).2 = ∑ i, (x i).2 :=
    map_sum (ContinuousLinearMap.snd ℝ ℝ ℝ) x Finset.univ
  ext <;> simp [fst,snd,outputLinear,unitTime,mulVec,dotProduct,vandermonde_apply,a,b,
    ← Fin.sum_univ_eq_sum_range]

#print axioms speed_series
#print axioms assemble_analytic
#print axioms assemble_output
end Wedge.Fold.Physical
