import SnellLaw
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Deriv
import Mathlib.Analysis.SpecialFunctions.Complex.Analytic
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Analysis.Analytic.Constructions
import Mathlib.Analysis.Analytic.IsolatedZeros
import Mathlib.Topology.Baire.CompleteMetrizable

/-! No travel-sign hypotheses are used in the analytic continuation. -/
namespace PhaseScan
open Real Set Filter Topology
noncomputable section

section
variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] {x : E}

private theorem sq_analytic {f : E → ℝ} (h : AnalyticAt ℝ f x) (p : 0 < f x) :
    AnalyticAt ℝ (fun y => √(f y)) x := by
  have ha := ((analyticAt_log p).comp h).mul
    (show AnalyticAt ℝ (fun _ : E => (1/2:ℝ)) x from analyticAt_const)
  apply ha.rexp.congr
  filter_upwards [continuousAt_const.eventually_lt h.continuousAt p] with y hy
  change Real.exp (Real.log (f y) * (1/2)) = √(f y)
  rw [Real.sqrt_eq_rpow, Real.rpow_def_of_pos hy]

private theorem an₁ {f : E → XY} (h : AnalyticAt ℝ f x) :
    AnalyticAt ℝ (fun y => (f y).1) x := (analyticAt_fst (p := f x)).comp h

private theorem an₂ {f : E → XY} (h : AnalyticAt ℝ f x) :
    AnalyticAt ℝ (fun y => (f y).2) x := (analyticAt_snd (p := f x)).comp h

private theorem andot {f g : E → XY} (a : AnalyticAt ℝ f x) (b : AnalyticAt ℝ g x) :
    AnalyticAt ℝ (fun y => dp (f y) (g y)) x :=
  ((an₁ a).mul (an₁ b)).add ((an₂ a).mul (an₂ b))

private theorem anstep {f g : E → XY} {k : E → ℝ} (a : AnalyticAt ℝ f x)
    (b : AnalyticAt ℝ k x) (c : AnalyticAt ℝ g x) :
    AnalyticAt ℝ (fun y => stepVec (f y) (k y) (g y)) x :=
  ((an₁ a).add (b.mul (an₁ c))).prod ((an₂ a).add (b.mul (an₂ c)))

private theorem analytic_stage (a : Glass) (b : E → BeamState) {f : E → ℝ}
    (p : AnalyticAt ℝ (fun y => (b y).p) x) (q : AnalyticAt ℝ (fun y => (b y).q) x)
    (t : AnalyticAt ℝ f x) (g : Guarded a (b x).q (f x)) :
    AnalyticAt ℝ (fun y => (a.trace (b y) (f y)).p) x ∧
    AnalyticAt ℝ (fun y => (a.trace (b y) (f y)).q) x := by
  have c (v : ℝ) : AnalyticAt ℝ (fun _ : E => v) x := analyticAt_const
  have u : AnalyticAt ℝ (fun y => face a.r (f y)) x :=
    ((c a.r).mul (Real.analyticAt_cos.comp t)).prod ((c a.r).mul (Real.analyticAt_sin.comp t))
  have h : AnalyticAt ℝ (fun y => a.h (b y).q) x :=
    sq_analytic ((c (a.n^2)).sub (andot q q)) (sub_pos.mpr g.1)
  have inc : AnalyticAt ℝ (fun y => a.inc (b y).q (f y)) x := h.sub (andot u q)
  have di : AnalyticAt ℝ (fun y => a.disc (b y).q (f y)) x :=
    (inc.pow 2).sub (c ((1+a.r^2)*(a.n^2-1)))
  have k : AnalyticAt ℝ (fun y => a.k (b y).q (f y)) x :=
    (inc.sub (sq_analytic di g.2.2.1)).div (c (1+a.r^2)) (by positivity)
  have z : AnalyticAt ℝ (fun y => a.z (b y).q (f y)) x := h.sub k
  have Q : AnalyticAt ℝ (fun y => a.out (b y).q (f y)) x := anstep q k u
  have L : AnalyticAt ℝ (fun y => a.travel (b y) (f y)) x :=
    (((c 3).add (andot u p)).mul h).div inc g.2.1.ne'
  have pos : 0 < a.h (b x).q := Real.sqrt_pos.mpr (sub_pos.mpr g.1)
  have exit := anstep p (L.div h pos.ne') q
  exact ⟨anstep exit (((c (3+a.G)).sub L).div z g.2.2.2.1.ne') Q,Q⟩

end

theorem snell_analytic {a b c : Glass} (ha : a.admissible) (hb : b.admissible)
    (hc : c.admissible) {x : BeamState} (hx : len x.q ≤ 0.05) :
    AnalyticOnNhd ℝ (rayScreen a b c x) univ := by
  intro t _
  obtain ⟨ga,_,gb,_,gc,_⟩ := snell_prior ha hb hc hx t
  let y : Motor → BeamState := fun s => a.trace x s.1
  let z : Motor → BeamState := fun s => b.trace (y s) s.2.1
  have s₁ : AnalyticAt ℝ (fun v : Motor => v.1) t := analyticAt_fst
  have s₂ : AnalyticAt ℝ (fun v : Motor => v.2) t := analyticAt_snd
  have ya := analytic_stage a (fun _ => x) analyticAt_const analyticAt_const s₁ ga
  have za := analytic_stage b y ya.1 ya.2 (an₁ s₂) gb
  exact (analytic_stage c z za.1 za.2 (an₂ s₂) gc).1

/-- A compact interval image under a real analytic arc contains no open disk. -/
theorem compact_arc_thin {F : ℝ → XY} (hF : AnalyticOnNhd ℝ F univ)
    {K : Set ℝ} (hK : IsCompact K) : interior (F '' K) = ∅ := by
  apply Set.eq_empty_of_forall_notMem
  rintro ⟨x,y⟩ h
  obtain ⟨u,hu,v,hv,sub⟩ := mem_nhds_prod_iff.mp (mem_interior_iff_mem_nhds.mp h)
  have inf (z : ℝ) (s : Set ℝ) (hs : s ∈ 𝓝 z) : s.Infinite := by
    obtain ⟨ε,he,H⟩ := Metric.mem_nhds_iff.mp hs
    rw [Real.ball_eq_Ioo] at H
    exact (Set.Ioo_infinite (by linarith : z-ε < z+ε)).mono H
  have ax : AnalyticOnNhd ℝ (fun t => (F t).1) univ := fun t ht => an₁ (hF t ht)
  let T := K ∩ (fun t => (F t).1) ⁻¹' {x}
  have kt : IsCompact T := hK.inter_right (isClosed_singleton.preimage
    (show Continuous (fun t => (F t).1) from continuous_iff_continuousAt.mpr
      fun t => (ax t (mem_univ _)).continuousAt))
  have dt : IsDiscrete T := by
    rw [isDiscrete_iff_forall_mem_exists_isOpen]
    intro t ht
    have ne : ∀ᶠ s in 𝓝[≠] t, (F s).1 ≠ x := by
      by_contra hne
      have he := ax.eqOn_of_preconnected_of_frequently_eq
        (g := fun _ => x) analyticOnNhd_const isPreconnected_univ (mem_univ t)
        (show ∃ᶠ s in 𝓝[≠] t, (F s).1 = x from hne)
      apply (inf x u hu).not_finite
      apply (Set.finite_singleton x).subset
      intro x' hx'
      obtain ⟨s,_,es⟩ := sub (show (x',y) ∈ u ×ˢ v from ⟨hx',mem_of_mem_nhds hv⟩)
      exact (congrArg Prod.fst es).symm.trans (he (mem_univ s))
    obtain ⟨w,hw,hw'⟩ := mem_nhdsWithin_iff_exists_mem_nhds_inter.mp ne
    obtain ⟨V,Vw,Vo,tV⟩ := mem_nhds_iff.mp hw
    refine ⟨V,Vo,Set.Subset.antisymm ?_ (singleton_subset_iff.mpr ⟨tV,ht⟩)⟩
    intro s hs
    exact show s = t from by
      by_contra H
      exact (hw' ⟨Vw hs.1,H⟩) hs.2.2
  apply (inf y v hv).not_finite
  apply ((kt.finite dt).image (fun s => (F s).2)).subset
  intro y' hy'
  obtain ⟨s,hs,es⟩ := sub (show (x,y') ∈ u ×ˢ v from ⟨mem_of_mem_nhds hu,hy'⟩)
  exact ⟨s,⟨hs,congrArg Prod.fst es⟩,congrArg Prod.snd es⟩

theorem analytic_arc_thin {F : ℝ → XY} (hF : AnalyticOnNhd ℝ F univ) :
    interior (range F) = ∅ := by
  let S (n : ℕ) := F '' Icc (-(n:ℝ)) (n:ℝ)
  have cf : Continuous F := continuous_iff_continuousAt.mpr
    fun x => (hF x (mem_univ _)).continuousAt
  have ho (n : ℕ) : IsOpen (S n)ᶜ := (isCompact_Icc.image cf).isClosed.isOpen_compl
  have hd (n : ℕ) : Dense (S n)ᶜ := by
    rw [dense_iff_closure_eq,closure_compl]
    have h : interior (S n) = ∅ := compact_arc_thin hF isCompact_Icc
    rw [h,compl_empty]
  have h := dense_iInter_of_isOpen ho hd
  have eq : (⋂ n, (S n)ᶜ) = (range F)ᶜ := by
    rw [← compl_iUnion]
    congr 1
    apply Set.Subset.antisymm
    · exact iUnion_subset fun _ => image_subset_range _ _
    · rintro _ ⟨t,rfl⟩
      obtain ⟨n,hn⟩ := exists_nat_gt |t|
      exact mem_iUnion.mpr ⟨n,t,abs_le.mp hn.le,rfl⟩
  rw [eq] at h
  exact interior_eq_empty_iff_dense_compl.mpr h

/-- The parameter set lives on the universal cover. Passive entries are unrestricted. -/
def ActiveLine (a b c : Glass) (U : Set Motor) : Prop :=
  ∃ p v : Motor, ∀ x ∈ U, ∃ t : ℝ,
    (a.active → x.1 = (p+t • v).1) ∧ (b.active → x.2.1 = (p+t • v).2.1) ∧
    (c.active → x.2.2 = (p+t • v).2.2)

theorem physical_thin_of_active_line {a b c : Glass} (ha : a.admissible)
    (hb : b.admissible) (hc : c.admissible) {x : BeamState} (hx : len x.q ≤ 0.05)
    {U : Set Motor} (line : ActiveLine a b c U) :
    interior (rayScreen a b c x '' U) = ∅ := by
  obtain ⟨p,v,hl⟩ := line
  let F : ℝ → XY := fun t => rayScreen a b c x (p+t • v)
  have hf : AnalyticOnNhd ℝ F univ := by
    intro t _
    have hv : AnalyticAt ℝ (fun s : ℝ => p+s • v) t :=
      (analyticAt_const (v := p)).add
        ((analyticAt_id (𝕜 := ℝ)).smul (analyticAt_const (v := v)))
    exact (snell_analytic ha hb hc hx _ (mem_univ _)).comp hv
  have sub : rayScreen a b c x '' U ⊆ range F := by
    rintro _ ⟨s,hs,rfl⟩
    obtain ⟨t,h₁,h₂,h₃⟩ := hl s hs
    exact ⟨t,(active_coordinates ha hb hc hx s (p+t • v) h₁ h₂ h₃).symm⟩
  exact Set.eq_empty_of_subset_empty ((interior_mono sub).trans_eq (analytic_arc_thin hf))

end
end PhaseScan

#print axioms PhaseScan.snell_analytic
#print axioms PhaseScan.compact_arc_thin
#print axioms PhaseScan.analytic_arc_thin
#print axioms PhaseScan.physical_thin_of_active_line
