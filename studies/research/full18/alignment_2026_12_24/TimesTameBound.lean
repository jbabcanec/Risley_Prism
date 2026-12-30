import TimesTen

/-! At an isolated coincidence the analytic displacement has a power
lower bound near the observed time. Positive reciprocal rational
constants make the family of such tests countable. -/
noncomputable section
namespace Wedge.Tame
open Set Filter Topology TopologicalSpace Wedge.AnalyticOptics Wedge.AnalyticOptics.Record
open Wedge.Tenth Wedge.Arbitrary Wedge.Fold Wedge.GlobalReduction
set_option maxHeartbeats 2200000
set_option maxRecDepth 5000
variable {τ : Times} {P : Set Parameters}

abbrev Pair := Parameters × Parameters
def radius (m : ℕ) : ℝ := 1 / ((m:ℝ)+1)
theorem radial (m : ℕ) : 0 < radius m := by unfold radius; positivity

def Guard (t : ℝ) (m n : ℕ) : Set Pair :=
  {p | ∀ u : ℝ, dist u t < radius m → valid p.1 u → valid p.2 u →
    dist u t ^ n * radius m ≤ ‖posn p.1 u - posn p.2 u‖}

theorem guard_exists {x y : Parameters} {t : ℝ} (ht : t ∈ matchAt x y)
    (empty : interior (matchAt x y) = ∅) : ∃ m n : ℕ, (x,y) ∈ Guard t m n := by
  let f (u : ℝ) := posn x u - posn y u
  have a : AnalyticAt ℝ f t := (analytic_time ht.1).sub (analytic_time ht.2.1)
  have non : ¬ ∀ᶠ u in 𝓝 t, f u = 0 := by
    intro vanish
    have op : IsOpen {u | valid x u ∧ valid y u} :=
      (localExposure.1.preimage (continuous_const.prodMk continuous_id)).inter
        (localExposure.1.preimage (continuous_const.prodMk continuous_id))
    have mem : t ∈ interior (matchAt x y) := by
      apply mem_interior_iff_mem_nhds.mpr
      filter_upwards [op.eventually_mem ⟨ht.1,ht.2.1⟩,vanish] with u ok z
      exact ⟨ok.1,ok.2,sub_eq_zero.mp z⟩
    rw [empty] at mem
    exact mem
  obtain ⟨n,g,ag,nz,eq⟩ := a.exists_eventuallyEq_pow_smul_nonzero_iff.mpr non
  have pos : 0 < ‖g t‖ := norm_pos_iff.mpr nz
  have lo : ∀ᶠ u in 𝓝 t, ‖g t‖/2 < ‖g u‖ :=
    continuousAt_const.eventually_lt ag.continuousAt.norm (by linarith)
  obtain ⟨r,rp,good⟩ := Metric.mem_nhds_iff.mp (eq.and lo)
  obtain ⟨m,hm⟩ := exists_nat_one_div_lt (lt_min rp (show 0 < ‖g t‖/2 by positivity))
  have mm : radius m < r ∧ radius m < ‖g t‖/2 := lt_min_iff.mp hm
  refine ⟨m,n,?_⟩
  intro u du _ _
  obtain ⟨e,l⟩ := good (show u ∈ Metric.ball t r from du.trans mm.1)
  change dist u t ^ n * radius m ≤ ‖f u‖
  rw [e,norm_smul,norm_pow,← dist_eq_norm]
  exact mul_le_mul_of_nonneg_left (mm.2.trans l).le (by positivity)

theorem guard_unique {x y : Parameters} {t u : ℝ} {m n : ℕ}
    (g : (x,y) ∈ Guard t m n) (du : dist u t < radius m) (h : u ∈ matchAt x y) :
    u = t := by
  by_contra d
  have bound : dist u t ^ n * radius m ≤ ‖posn x u - posn y u‖ := g u du h.1 h.2.1
  rw [h.2.2,sub_self,norm_zero] at bound
  exact (mul_pos (pow_pos (dist_pos.mpr d) n) (radial m)).not_ge bound

theorem guard_closed (t : ℝ) (m n : ℕ) : IsClosed (Guard t m n) := by
  apply isOpen_compl_iff.mp
  apply isOpen_iff_mem_nhds.mpr
  intro p hp
  change ¬ ∀ u : ℝ, dist u t < radius m → valid p.1 u → valid p.2 u →
    dist u t ^ n * radius m ≤ ‖posn p.1 u - posn p.2 u‖ at hp
  push Not at hp
  obtain ⟨u,du,vx,vy,lt⟩ := hp
  have cx : Continuous (fun z : Pair => (z.1,u)) := continuous_fst.prodMk continuous_const
  have cy : Continuous (fun z : Pair => (z.2,u)) := continuous_snd.prodMk continuous_const
  have a : ContinuousAt (fun z : Pair => posn z.1 u) p :=
    (localExposure.2 (p.1,u) vx).comp (f:=fun z : Pair => (z.1,u)) cx.continuousAt
  have b : ContinuousAt (fun z : Pair => posn z.2 u) p :=
    (localExposure.2 (p.2,u) vy).comp (f:=fun z : Pair => (z.2,u)) cy.continuousAt
  have near : ∀ᶠ z : Pair in 𝓝 p, ‖posn z.1 u - posn z.2 u‖ < dist u t ^ n * radius m :=
    (a.sub b).norm.eventually_lt continuousAt_const lt
  filter_upwards [(localExposure.1.preimage cx).eventually_mem vx,
    (localExposure.1.preimage cy).eventually_mem vy,near] with z x y e
  exact fun h => e.not_ge (h u du x y)

#print axioms guard_exists
#print axioms guard_unique
#print axioms guard_closed
end Wedge.Tame
