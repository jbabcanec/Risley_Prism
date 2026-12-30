import SignsFamily
import PolyBase

/-! Near a point, the nonzero generators have stable signs. A single
sum of squares forces all remaining generators to vanish. Only finitely
many such analytic equations are needed as the point varies. -/

noncomputable section
namespace Wedge.Local
open Set Filter Topology Wedge.Formula Wedge.Formula.Signs Wedge.Tame
open Wedge.Tenth Wedge.AnalyticOptics Wedge.AnalyticOptics.Record
set_option maxHeartbeats 2200000
set_option maxRecDepth 4000

theorem stable_sign {f : Trials → ℝ} {x : Trials} (c : ContinuousAt f x)
    (a : f x ≠ 0) : ∀ᶠ y in 𝓝 x, (0 < f x ↔ 0 < f y) := by
  rcases lt_or_gt_of_ne a with h|h
  · filter_upwards [c.eventually (Iio_mem_nhds h)] with y hy
    exact iff_of_false (not_lt_of_ge h.le) (not_lt_of_ge (le_of_lt (show f y < 0 from hy)))
  filter_upwards [c.eventually (Ioi_mem_nhds h)] with y hy
  exact iff_of_true h hy

theorem analytic_zero_tests {F : Set Scalar} (fin : F.Finite)
    (good : ∀ f ∈ F, AnalyticOnNhd ℝ f univ) :
    ∃ G : Set Scalar, G.Finite ∧ (∀ g ∈ G, AnalyticOnNhd ℝ g univ) ∧
      ∀ x : Trials, ∃ g ∈ G, g x = 0 ∧
        ∀ᶠ y in 𝓝 x, g y = 0 → ∀ f ∈ F, (0 < f x ↔ 0 < f y) := by
  induction F,fin using Set.Finite.induction_on with
  | empty =>
    refine ⟨{fun _ => 0},finite_singleton _,?_,?_⟩
    · intro g h
      rw [mem_singleton_iff.mp h]
      exact fun _ _ => analyticAt_const
    exact fun x => ⟨_,rfl,rfl,Eventually.of_forall fun _ _ _ h => False.elim h⟩
  | @insert f H _ _ ih =>
    have a := good f (mem_insert _ _)
    obtain ⟨G,s,v,localG⟩ := ih (fun h k => good h (mem_insert_of_mem _ k))
    let step (g : Scalar) (z : Trials) := (f z)^2 + (g z)^2
    refine ⟨G ∪ (step '' G),s.union (s.image step),?_,?_⟩
    · rintro g (m|⟨k,h,rfl⟩)
      · exact v g m
      intro z b
      exact ((a z b).pow 2).add ((v k h z b).pow 2)
    intro x
    obtain ⟨g,m,zero,near⟩ := localG x
    by_cases e : f x = 0
    · refine ⟨step g,Or.inr ⟨g,m,rfl⟩,by simp [step,e,zero],?_⟩
      filter_upwards [near] with y hy
      intro z
      change (f y)^2 + (g y)^2 = 0 at z
      have fy : f y = 0 := by nlinarith [sq_nonneg (g y)]
      have gy : g y = 0 := by nlinarith [sq_nonneg (f y)]
      intro h b
      rcases mem_insert_iff.mp b with rfl|k
      · rw [e,fy]
      exact hy gy h k
    refine ⟨g,Or.inl m,zero,?_⟩
    filter_upwards [near,stable_sign (a x (mem_univ _)).continuousAt e] with y hy fy
    intro z h b
    rcases mem_insert_iff.mp b with rfl|k
    · exact fy
    exact hy z h k

#print axioms stable_sign
#print axioms analytic_zero_tests
end Wedge.Local
