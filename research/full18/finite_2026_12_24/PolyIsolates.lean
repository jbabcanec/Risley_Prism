import PolyMinimal
import PolyReduce

/-! Local constancy descends through an arbitrary monic equation
with real analytic coefficients, including all multiple roots. -/
noncomputable section
namespace Wedge.Local
open Set Filter Topology
open scoped BigOperators
set_option maxHeartbeats 2000000
set_option maxRecDepth 4000
variable {E : Type} [NormedAddCommGroup E] [NormedSpace ℝ E]
variable {p : E} {T : E → ℝ}


namespace Vertical

theorem descent (ih : ∀ f : E → ℝ, AnalyticAt ℝ f p → Isolates p T f)
    (b : ℕ → E → ℝ) (hb : AtBase p b) (m : ℕ) (lead : ∀ x, b m x ≠ 0) :
    Isolates (p,(0:ℝ)) (fun z => T z.1) (fun z => poly b (m+1) z.1 z.2) := by
  classical
  unfold Isolates
  apply Filter.mem_iff_ultrafilter.mpr
  intro L near
  change ∀ᶠ z in (L : Filter (E × ℝ)), poly b (m+1) z.1 z.2 = 0 →
    (∀ᶠ w in 𝓝 z, poly b (m+1) w.1 w.2 = 0 → T w.1 = T z.1) → T z.1 = T p
  apply Ultrafilter.eventually_imp.mpr
  intro root
  apply Ultrafilter.eventually_imp.mpr
  intro same
  have ex : ∃ d, Witness p L d :=
    ⟨m,b,hb,Eventually.of_forall (fun z => lead z.1),root⟩
  let d := Nat.find ex
  have small : ∀ i < d, ¬ Witness p L i := fun _ h => Nat.find_min ex h
  obtain ⟨a,ha,hg,zero⟩ := (Nat.find_spec ex : Witness p L d)
  have regular := simple small ha hg zero
  obtain ⟨j,hj,c,hc,eq⟩ := reduce ha d (m+1) b hb
  have rem : ∀ᶠ z in (L : Filter (E × ℝ)), poly c j z.1 z.2 = 0 := by
    filter_upwards [root,hg,zero] with z r k v
    exact (eq _ _ k v).mp r
  have all := vanished small hc hj rem
  let f (x : E) := ∑ i ∈ Finset.range j, (c i x) ^ 2
  have af : AnalyticAt ℝ f p :=
    Finset.analyticAt_fun_sum (f:=fun i x => (c i x)^2) _ (fun i _ => (hc i).pow _)
  have first : Tendsto Prod.fst (L : Filter (E × ℝ)) (𝓝 p) :=
    (continuous_fst.tendsto (p,(0:ℝ))).mono_left near
  have ad : ∀ᶠ x in 𝓝 p, ∀ i ∈ Finset.range (d+1), AnalyticAt ℝ (a i) x :=
    (Finset.eventually_all _).mpr (fun i _ => (ha i).eventually_analyticAt)
  filter_upwards [first.eventually (ih f af), first.eventually ad, all, same, hg, zero, regular]
    with z local_base analytic_c vanish here g r s
  apply local_base
  · exact Finset.sum_eq_zero (fun i h => by rw [vanish i h]; norm_num)
  · let S := {w : E × ℝ | poly b (m+1) w.1 w.2 = 0 → T w.1 = T z.1}
    have lifted := lift analytic_c r s (show S ∈ 𝓝 (z.1,z.2) from here)
    have stays := (analytic_c d (Finset.mem_range.mpr (Nat.lt_succ_self d))).continuousAt.eventually_ne g
    filter_upwards [lifted,stays] with y hy ay
    intro fy
    obtain ⟨w,hw,aw⟩ := hy
    change poly b (m+1) y w = 0 → T y = T z.1 at hw
    apply hw
    apply (eq y w ay aw).mpr
    have every : ∀ i ∈ Finset.range j, (c i y)^2 = 0 :=
      (Finset.sum_eq_zero_iff_of_nonneg (fun i _ => sq_nonneg (c i y))).mp fy
    apply Finset.sum_eq_zero
    intro i hi
    rw [sq_eq_zero_iff.mp (every i hi),zero_mul]

#print axioms descent
end Vertical

theorem poly_isolates (ih : ∀ f : E → ℝ, AnalyticAt ℝ f p → Isolates p T f)
    (m : ℕ) (c : Fin m → E → ℝ) (ac : ∀ i, AnalyticAt ℝ (c i) p) :
    Isolates (p,(0:ℝ)) (fun z => T z.1)
      (fun z => z.2 ^ m + ∑ i : Fin m, c i z.1 * z.2 ^ i.val) := by
  let b (i : ℕ) (x : E) := if h : i < m then c ⟨i,h⟩ x else 1
  have hb : Vertical.AtBase p b := by
    intro i
    by_cases h : i < m
    · simp only [b,dif_pos h]
      exact ac ⟨i,h⟩
    · simp only [b,dif_neg h]
      exact analyticAt_const
  have same : (fun z : E × ℝ => z.2 ^ m + ∑ i : Fin m, c i z.1 * z.2 ^ i.val) =
      (fun z => Vertical.poly b (m+1) z.1 z.2) := by
    funext z
    rw [Vertical.poly,Finset.sum_range_succ,← Fin.sum_univ_eq_sum_range]
    simp [b,add_comm]
  rw [same]
  exact Vertical.descent ih b hb m (fun _ => by simp [b])

#print axioms poly_isolates
end Wedge.Local
