import SingularCompression
import Mathlib.Analysis.Convex.Contractible
import Mathlib.Analysis.Normed.Module.Connected
import Mathlib.Analysis.Complex.CoveringMap
import Mathlib.Topology.Homotopy.Lifting
import Mathlib.Topology.Homotopy.Contractible
import Mathlib.Analysis.Normed.Module.Convex
import Mathlib.Topology.Order.IntermediateValue
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Analysis.Calculus.InverseFunctionTheorem.Analytic
import Mathlib.Analysis.Analytic.IsolatedZeros
import Mathlib.Topology.Baire.CompleteMetrizable
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.LinearCombination
import Mathlib.Tactic.Module
import Mathlib.Tactic.NormNum
import Mathlib.Analysis.Convex.Topology
import Mathlib.Analysis.Analytic.Constructions
import Mathlib.Tactic.FieldSimp

/-!
Continuous planar maps analytic on individual segments of a convex set.
The rectangle lemma and vertical analytic order replace joint rank arguments.
The relative factorization uses analytic extensions on closed segments.
The compact chord theorem needs analyticity only on the open segments.
-/

namespace PhaseScan
open Filter Set Topology

private theorem same_edge {f : ℝ → ℝ} {a b : ℝ} (hab : a ≤ b) (hf : Continuous f)
    (hne : ∀ s ∈ Icc a b, f s ≠ 0) : 0 < f a * f b := by
  have ha := hne a (left_mem_Icc.mpr hab)
  have hb := hne b (right_mem_Icc.mpr hab)
  rcases lt_or_gt_of_ne ha with ha|ha <;> rcases lt_or_gt_of_ne hb with hb|hb
  · exact mul_pos_of_neg_of_neg ha hb
  · obtain ⟨s,hs,h⟩ := intermediate_value_Icc hab hf.continuousOn
      (show (0:ℝ) ∈ Icc (f a) (f b) from ⟨ha.le,hb.le⟩)
    exact (hne s hs h).elim
  · obtain ⟨s,hs,h⟩ := intermediate_value_Icc hab (hf.neg.continuousOn)
      (show (0:ℝ) ∈ Icc (-f a) (-f b) from ⟨by linarith,by linarith⟩)
    exact (hne s hs (neg_eq_zero.mp h)).elim
  · exact mul_pos ha hb

/-- Planar intermediate value by a continuous complex square root.
Left and right edges fix the signs of different components of the root. -/
theorem rectangle_hit {a b c d : ℝ} (hab : a ≤ b) (hcd : c ≤ d)
    (A B : ℝ × ℝ → ℝ) (ca : ContinuousOn A (Icc a b ×ˢ Icc c d))
    (cb : ContinuousOn B (Icc a b ×ˢ Icc c d))
    (left : ∀ v ∈ Icc c d, A (a,v) < 0)
    (right : ∀ v ∈ Icc c d, 0 < A (b,v))
    (bottom : ∀ u ∈ Icc a b, B (u,c) < 0)
    (top : ∀ u ∈ Icc a b, 0 < B (u,d)) :
    ∃ p ∈ Icc a b ×ˢ Icc c d, A p = 0 ∧ B p = 0 := by
  by_contra h
  let S := Icc a b ×ˢ Icc c d
  let proj : ℝ × ℝ → ℝ × ℝ := fun p => (max a (min p.1 b), max c (min p.2 d))
  have mem (p : ℝ × ℝ) : proj p ∈ S :=
    ⟨⟨le_max_left _ _,max_le hab (min_le_right _ _)⟩,
      ⟨le_max_left _ _,max_le hcd (min_le_right _ _)⟩⟩
  have fix (p : ℝ × ℝ) (hp : p ∈ S) : proj p = p := by
    simp only [proj,min_eq_left hp.1.2,min_eq_left hp.2.2,max_eq_right hp.1.1,
      max_eq_right hp.2.1,Prod.mk.eta]
  have cp : Continuous proj := by unfold proj; fun_prop
  let W := fun p => (A (proj p) : ℂ) + B (proj p) * Complex.I
  have cw : Continuous W := by
    have cx : Continuous (A ∘ proj) := ca.comp_continuous cp mem
    have cy : Continuous (B ∘ proj) := cb.comp_continuous cp mem
    exact (Complex.continuous_ofReal.comp cx).add ((Complex.continuous_ofReal.comp cy).mul continuous_const)
  have hw (p : ℝ × ℝ) : W p ≠ 0 := by
    intro he
    exact h ⟨proj p,mem p,by simpa [W] using congrArg Complex.re he,
      by simpa [W] using congrArg Complex.im he⟩
  obtain ⟨L, ⟨_, heq⟩, _⟩ := Complex.isCoveringMapOn_exp.existsUnique_continuousMap_lifts
    (⟨W, cw⟩ : C(ℝ × ℝ, ℂ)) (a₀ := 0) (e₀ := Complex.log (W 0))
    (Complex.exp_log (hw 0)) hw
  let R := fun p => Complex.exp (L p / 2)
  have cr : Continuous R := by unfold R; fun_prop
  let X := fun p => (R p).re
  let Y := fun p => (R p).im
  have cx : Continuous X := Complex.continuous_re.comp cr
  have cy : Continuous Y := Complex.continuous_im.comp cr
  have sq (p : ℝ × ℝ) (hp : p ∈ S) :
      X p * X p - Y p * Y p = A p ∧ X p * Y p + Y p * X p = B p := by
    have he : R p * R p = W p := by
      unfold R
      rw [← Complex.exp_add,add_halves]
      exact congrFun heq p
    exact ⟨by simpa [X,Y,W,fix p hp] using congrArg Complex.re he,
      by simpa [X,Y,W,fix p hp] using congrArg Complex.im he⟩
  have ha := left_mem_Icc.mpr hab
  have hb := right_mem_Icc.mpr hab
  have hc := left_mem_Icc.mpr hcd
  have hd := right_mem_Icc.mpr hcd
  have l : 0 < Y (a,c)*Y (a,d) := by
    apply same_edge (f:=fun s => Y (a,s)) hcd (cy.comp (continuous_const.prodMk continuous_id))
    intro v hv he
    have e := (sq (a,v) ⟨ha,hv⟩).1
    rw [he] at e
    nlinarith only [left v hv,e,sq_nonneg (X (a,v))]
  have r : 0 < X (b,c)*X (b,d) := by
    apply same_edge (f:=fun s => X (b,s)) hcd (cx.comp (continuous_const.prodMk continuous_id))
    intro v hv he
    have e := (sq (b,v) ⟨hb,hv⟩).1
    rw [he] at e
    nlinarith only [right v hv,e,sq_nonneg (Y (b,v))]
  have hbot : 0 < X (a,c)*X (b,c) := by
    apply same_edge (f:=fun s => X (s,c)) hab (cx.comp (continuous_id.prodMk continuous_const))
    intro u hu he
    have e := (sq (u,c) ⟨hu,hc⟩).2
    rw [he] at e
    linarith only [bottom u hu,e]
  have htop : 0 < X (a,d)*X (b,d) := by
    apply same_edge (f:=fun s => X (s,d)) hab (cx.comp (continuous_id.prodMk continuous_const))
    intro u hu he
    have e := (sq (u,d) ⟨hu,hd⟩).2
    rw [he] at e
    linarith only [top u hu,e]
  have h1 : X (a,c)*Y (a,c) < 0 := by linarith only [(sq (a,c) ⟨ha,hc⟩).2,bottom a ha]
  have h2 : 0 < X (a,d)*Y (a,d) := by linarith only [(sq (a,d) ⟨ha,hd⟩).2,top a ha]
  have ee : X (a,c) * X (a,d) * (X (b,c) * X (b,d)) = X (a,c)*X (b,c)*(X (a,d)*X (b,d)) := by ring
  have xa := pos_of_mul_pos_left ((mul_pos hbot htop).trans_eq ee.symm) r.le
  linarith only [mul_pos xa l, mul_neg_of_neg_of_pos h1 h2]

private theorem lower_analytic {g : ℝ → ℝ} (hg : AnalyticAt ℝ g 0)
    (h : ¬ ∀ᶠ y in 𝓝 (0:ℝ), g y = 0) :
    ∃ (k : ℕ) (i : Bool), ∀ᶠ s in 𝓝 (0:ℝ), 0 ≤ s →
      s^(k+1) ≤ (if i then 1 else (-1:ℝ)) * g s := by
  obtain ⟨k,f,hf,hf0,hfg⟩ := hg.exists_eventuallyEq_pow_smul_nonzero_iff.mpr h
  obtain ⟨i,hi⟩ : ∃ i : Bool, 0 < (if i then 1 else (-1:ℝ)) * f 0 := by
    rcases lt_or_gt_of_ne hf0 with h|h
    · exact ⟨false, by simpa using h⟩
    · exact ⟨true, by simpa using h⟩
  refine ⟨k,i,?_⟩
  have hbelow : ∀ᶠ s in 𝓝 (0:ℝ), s < (if i then 1 else (-1:ℝ)) * f s :=
    (continuousAt_id.eventually_lt (continuousAt_const.mul hf.continuousAt) hi)
  filter_upwards [hfg,hbelow] with s hs hs' hs0
  change g s = (s-0)^k • f s at hs
  rw [hs,smul_eq_mul,sub_zero,pow_succ,mul_left_comm (if i then (1:ℝ) else -1)]
  exact mul_le_mul_of_nonneg_left hs'.le (pow_nonneg hs0 _)

private theorem interval_in {U : Set ℝ} {x : ℝ} (h : U ∈ 𝓝 x) :
    ∃ a b : ℝ, a < x ∧ x < b ∧ Icc a b ⊆ U := by
  obtain ⟨ε,hε,hsub⟩ := Metric.mem_nhds_iff.mp h
  refine ⟨x-ε/2,x+ε/2,by linarith, by linarith,?_⟩
  intro y hy
  apply hsub
  rw [Metric.mem_ball, Real.dist_eq, abs_lt]
  constructor <;> linarith [hy.1,hy.2]

/-- On some interval one common sign and one power bound work on every vertical. -/
private theorem uniform_vertical_order {t : ℝ} (D : ℝ × ℝ → ℝ) (hc : Continuous D)
    (he : ∀ᶠ u in 𝓝 t, ∃ (k : ℕ) (i : Bool), ∀ᶠ s in 𝓝 (0:ℝ), 0 ≤ s →
      s^(k+1) ≤ (if i then 1 else (-1:ℝ)) * D (u,s))
    (bot : ∀ᶠ u in 𝓝 t, D (u,0) = 0) (P : ℝ → Prop) (hp : ∀ᶠ u in 𝓝 t, P u) :
    ∃ (a b e z : ℝ) (k : ℕ), a < b ∧ 0 < e ∧ z ≠ 0 ∧
      (∀ u ∈ Icc a b, D (u,0) = 0 ∧ P u) ∧
      ∀ u ∈ Icc a b, ∀ s ∈ Icc 0 e, s^(k+1) ≤ z * D (u,s) := by
  let J := {u | (∃ (k : ℕ) (i : Bool), ∀ᶠ s in 𝓝 (0:ℝ), 0 ≤ s →
      s^(k+1) ≤ (if i then 1 else (-1:ℝ)) * D (u,s)) ∧ D (u,0) = 0 ∧ P u}
  have hJ : J ∈ 𝓝 t := he.and (bot.and hp)
  let T : ℕ × ℕ × Bool → Set ℝ := fun m =>
    ⋂ s ∈ Icc (0:ℝ) (1/((m.1:ℝ)+1)), {u | s^(m.2.1+1) ≤
       (if m.2.2 then 1 else (-1:ℝ)) * D (u,s)}
  have closed (m : ℕ × ℕ × Bool) : IsClosed (T m) := by
    exact isClosed_iInter fun s => isClosed_iInter fun _ => isClosed_le continuous_const
      (continuous_const.mul (hc.comp (continuous_id.prodMk continuous_const)))
  have cover : J ⊆ ⋃ m, T m := by
    intro u hu
    obtain ⟨k,i,hki⟩ := hu.1
    obtain ⟨ε,hε,hsub⟩ := Metric.mem_nhds_iff.mp hki
    obtain ⟨n,hn⟩ := exists_nat_one_div_lt hε
    refine mem_iUnion.mpr ⟨(n,k,i),mem_iInter.mpr fun s => mem_iInter.mpr fun hs => ?_⟩
    have hin : s ∈ Metric.ball (0:ℝ) ε := by
      rw [Metric.mem_ball, Real.dist_eq, sub_zero, abs_of_nonneg hs.1]
      exact lt_of_le_of_lt hs.2 hn
    exact hsub hin hs.1
  let V : ℕ × ℕ × Bool → Set ℝ := fun m => (T m)ᶜ ∪ interior (T m)
  have ho (m) : IsOpen (V m) := (closed m).isOpen_compl.union isOpen_interior
  have hd (m) : Dense (V m) := by
    apply dense_iff_inter_open.mpr
    intro U hU hne
    by_cases hs : U ⊆ T m
    · obtain ⟨x,hx⟩ := hne
      exact ⟨x,hx,Or.inr (interior_maximal hs hU hx)⟩
    · obtain ⟨x,hx,hx'⟩ := Set.not_subset.mp hs
      exact ⟨x,hx,Or.inl hx'⟩
  have hd' : Dense (⋂ m, V m) := dense_iInter_of_isOpen ho hd
  obtain ⟨v,hv,hv'⟩ := dense_iff_inter_open.mp hd' (interior J) isOpen_interior
    ⟨t,mem_interior_iff_mem_nhds.mpr hJ⟩
  obtain ⟨m,hm⟩ := mem_iUnion.mp (cover (interior_subset hv))
  have hint : v ∈ interior (T m) := (mem_iInter.mp hv' m).resolve_left (not_not.mpr hm)
  obtain ⟨a,b,hl,hr,hsub⟩ := interval_in (inter_mem (mem_interior_iff_mem_nhds.mp hv)
    (mem_interior_iff_mem_nhds.mp hint))
  refine ⟨a,b,1/((m.1:ℝ)+1),if m.2.2 then 1 else -1,m.2.1,hl.trans hr,by positivity,
    by split <;> norm_num,fun u hu => (hsub hu).1.2,?_⟩
  intro u hu s hs
  exact mem_iInter.mp (mem_iInter.mp (hsub hu).2 s) hs

/-- A continuous family of analytic vertical traces above a horizontal
bottom edge cannot leave that edge when its whole image is thin. -/
private theorem horizontal {x d : ℝ} (hd : 0 < d)
    (H : ℝ × ℝ → ℝ × ℝ) (hc : Continuous H) (ht : interior (range H) = ∅)
    (b : ℝ → ℝ) (hb : Continuous b)
    (hbot : ∀ᶠ u in 𝓝 x, H (u,0) = (u,b u))
    (han : ∀ᶠ u in 𝓝 x, ∃ g : ℝ → ℝ, AnalyticOnNhd ℝ g (Icc 0 d) ∧
      ∀ s ∈ Icc 0 d, g s = (H (u,s)).2 - b (H (u,s)).1) :
    ∀ s ∈ Icc 0 d, (H (x,s)).2 = b (H (x,s)).1 := by
  intro s hs
  let D := fun p => (H p).2 - b (H p).1
  have cd : Continuous D := hc.snd.sub (hb.comp hc.fst)
  by_contra h
  have ne : D (x,s) ≠ 0 := sub_ne_zero.mpr h
  have ce : Continuous (fun u => D (u,s)) := cd.comp (continuous_id.prodMk continuous_const)
  have hne : ∀ᶠ u in 𝓝 x, D (u,s) ≠ 0 := ce.continuousAt.eventually_ne ne
  have he : ∀ᶠ u in 𝓝 x, ∃ (k : ℕ) (i : Bool), ∀ᶠ v in 𝓝 (0:ℝ), 0 ≤ v →
      v^(k+1) ≤ (if i then 1 else (-1:ℝ)) * D (u,v) := by
    filter_upwards [han,hne] with u hu hnu
    obtain ⟨g,hg,hg'⟩ := hu
    have hn : ¬ ∀ᶠ y in 𝓝 (0:ℝ), g y = 0 := by
      intro hy
      have hEq : EqOn g (fun _ => 0) (Icc 0 d) := hg.eqOn_of_preconnected_of_eventuallyEq
        (fun _ _ => analyticAt_const) isPreconnected_Icc (left_mem_Icc.mpr hd.le) hy
      exact hnu ((hg' _ hs).symm.trans (hEq hs))
    obtain ⟨k,i,hki⟩ := lower_analytic (hg _ (left_mem_Icc.mpr hd.le)) hn
    refine ⟨k,i,?_⟩
    filter_upwards [hki,Iio_mem_nhds hd] with v hv hv' hv0
    have hvd : v < d := hv'
    exact (show g v = D (u,v) from hg' v ⟨hv0,hvd.le⟩) ▸ hv hv0
  have bot : ∀ᶠ u in 𝓝 x, D (u,0) = 0 := by
    filter_upwards [hbot] with u hu
    simp [D,hu]
  obtain ⟨l,r,e,z,k,hlr,hpos,hz,h0,hbound⟩ := uniform_vertical_order D cd he bot (fun u => H (u,0) = (u,b u)) hbot
  have hlt : (H (l,0)).1 < (H (r,0)).1 := by
    rw [(h0 _ (left_mem_Icc.mpr hlr.le)).2,(h0 _ (right_mem_Icc.mpr hlr.le)).2]
    exact hlr
  obtain ⟨a,ha,ha'⟩ := exists_between hlt
  obtain ⟨a',ha'',ha'''⟩ := exists_between ha'
  have cl : Continuous (fun v => (H (l,v)).1) := hc.fst.comp (continuous_const.prodMk continuous_id)
  have cr : Continuous (fun v => (H (r,v)).1) := hc.fst.comp (continuous_const.prodMk continuous_id)
  have small : ∀ᶠ v in 𝓝 (0:ℝ), (H (l,v)).1 < a ∧ a' < (H (r,v)).1 ∧ v < e :=
    (cl.continuousAt.tendsto.eventually_lt_const ha).and
      ((cr.continuousAt.tendsto.eventually_const_lt ha''').and (Iio_mem_nhds hpos))
  obtain ⟨u,δ,hu,hδ,hsub⟩ := interval_in small
  have hδe : δ < e := (hsub (right_mem_Icc.mpr (hu.trans hδ).le)).2.2
  let U := {p : ℝ × ℝ | p.1 ∈ Ioo a a' ∧ z * (p.2 - b p.1) ∈ Ioo 0 (δ^(k+1))}
  have ho : IsOpen U := (isOpen_Ioo.preimage continuous_fst).inter
    (isOpen_Ioo.preimage (continuous_const.mul (continuous_snd.sub (hb.comp continuous_fst))))
  have hU : U.Nonempty := by
    obtain ⟨v,hv,hv'⟩ := exists_between ha''
    obtain ⟨w,hw,hw'⟩ := exists_between (pow_pos hδ (k+1))
    refine ⟨(v,w/z+b v),⟨hv,hv'⟩,?_⟩
    change z * (w/z+b v - b v) ∈ Ioo 0 (δ^(k+1))
    rw [add_sub_cancel_right,mul_div_cancel₀ _ hz]
    exact ⟨hw,hw'⟩
  have hfull : U ⊆ range H := by
    rintro ⟨v,w⟩ ⟨⟨hv,hv'⟩,hw,hw'⟩
    let t := z * (w - b v)
    change 0 < t at hw
    change t < δ^(k+1) at hw'
    change a < v at hv
    change v < a' at hv'
    let A := fun p => (H p).1 - v
    let B := fun p => z * D p - t
    have ca : Continuous A := hc.fst.sub continuous_const
    have cb : Continuous B := (continuous_const.mul cd).sub continuous_const
    obtain ⟨p,_,ha0,hb0⟩ := rectangle_hit hlr.le hδ.le A B ca.continuousOn cb.continuousOn
      (fun s hs => sub_neg.mpr ((hsub (show s ∈ Icc u δ from ⟨hu.le.trans hs.1,hs.2⟩)).1.trans hv))
      (fun s hs => sub_pos.mpr (hv'.trans (hsub (show s ∈ Icc u δ from ⟨hu.le.trans hs.1,hs.2⟩)).2.1))
      (fun s hs => sub_neg.mpr (by rw [(h0 s hs).1,mul_zero]; exact hw))
      (fun s hs => sub_pos.mpr (hw'.trans_le (hbound s hs δ ⟨hδ.le,hδe.le⟩)))
    have hp1 : (H p).1 = v := sub_eq_zero.mp ha0
    have hp2 : (H p).2 - b (H p).1 = w - b v :=
      mul_left_cancel₀ hz (sub_eq_zero.mp hb0)
    rw [hp1] at hp2
    exact ⟨p,Prod.ext hp1 (by dsimp; linarith only [hp2])⟩
  obtain ⟨p,hp⟩ := hU
  have := interior_maximal hfull ho hp
  rw [ht] at this
  exact this

/-- Extend a locally continuous map of one variable by clamping to a small interval. -/
private theorem extend_near {E : Type*} [TopologicalSpace E] {x : ℝ} (g : ℝ → E)
    (h : ∀ᶠ u in 𝓝 x, ContinuousAt g u) {P : E → Prop}
    (hp : ∀ᶠ u in 𝓝 x, P (g u)) :
    ∃ f : ℝ → E, Continuous f ∧ (∀ u, P (f u)) ∧ f =ᶠ[𝓝 x] g := by
  obtain ⟨l,r,hl,hr,hsub⟩ := interval_in (h.and hp)
  let clip := fun t : ℝ => max l (min t r)
  have mem (t : ℝ) : clip t ∈ Icc l r :=
    ⟨le_max_left _ _,max_le (hl.trans hr).le (min_le_right _ _)⟩
  have co : Continuous clip := by unfold clip; fun_prop
  refine ⟨g ∘ clip,continuous_iff_continuousAt.mpr (fun t =>
    (hsub (mem t)).1.comp co.continuousAt),fun t => (hsub (mem t)).2,?_⟩
  filter_upwards [Icc_mem_nhds hl hr] with t ht
  simp only [Function.comp_apply,clip,min_eq_left ht.2,max_eq_right ht.1]

/-- Transfer a regular piece of a trace to each ray leaving it. All
analyticity in the ray direction comes from the single segment in K. -/
theorem regular_ray {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    {F : E → ℝ × ℝ} {K : Set E}
    (hc : ContinuousOn F K) (ht : interior (F '' K) = ∅) (hk : Convex ℝ K)
    (hline : ∀ x ∈ K, ∀ y ∈ K, ∃ f : ℝ → ℝ × ℝ, AnalyticOnNhd ℝ f (Icc 0 1) ∧
      ∀ s ∈ Icc (0:ℝ) 1, f s = F (x + s • (y-x)))
    {L : ℝ → E} {t : ℝ} (hL : Continuous L) (hm : ∀ᶠ u in 𝓝 t, L u ∈ K)
    (hx : AnalyticAt ℝ (fun u => (F (L u)).1) t)
    (hy : AnalyticAt ℝ (fun u => (F (L u)).2) t)
    (hd : deriv (fun u => (F (L u)).1) t ≠ 0)
    {P : ℝ × ℝ → Prop} (ha : ∀ᶠ u in 𝓝 t, P (F (L u))) {z : E} (hz : z ∈ K) :
    ∀ᶠ s in 𝓝[>] (0:ℝ), P (F (L t + s • (z - L t))) := by
  let X := fun u => (F (L u)).1
  let Y := fun u => (F (L u)).2
  let x := X t
  let v := HasStrictDerivAt.localInverse X (deriv X t) t hx.hasStrictDerivAt hd
  have hv : AnalyticAt ℝ v x := hx.analyticAt_localInverse hd
  have hvx : v x = t := (hx.hasStrictDerivAt.eventually_left_inverse hd).self_of_nhds
  have hXv : ∀ᶠ u in 𝓝 x, X (v u) = u := hx.hasStrictDerivAt.eventually_right_inverse hd
  have hvt : Tendsto v (𝓝 x) (𝓝 t) := hvx ▸ hv.continuousAt.tendsto
  have hg : ∀ᶠ u in 𝓝 x, ContinuousAt (L ∘ v) u := by
    filter_upwards [hv.eventually_analyticAt] with u hu
    exact hL.continuousAt.comp hu.continuousAt
  obtain ⟨w,cw,hmem,hw⟩ := extend_near (L ∘ v) hg (P:=fun e => e ∈ K) (hvt.eventually hm)
  have hba : AnalyticAt ℝ (Y ∘ v) x := (show AnalyticAt ℝ Y (v x) by rw [hvx]; exact hy).comp hv
  obtain ⟨b,hb,_,he⟩ := extend_near (Y ∘ v)
    (hba.eventually_analyticAt.mono (fun _ h => h.continuousAt))
    (P:=fun _ => True) (Eventually.of_forall fun _ => trivial)
  have hab : AnalyticAt ℝ b x := hba.congr he.symm
  let ray : ℝ × ℝ → E := fun p => w p.1 + max 0 (min p.2 1) • (z - w p.1)
  have cry : Continuous ray := by unfold ray; fun_prop
  have hray (p : ℝ × ℝ) : ray p ∈ K := by
    let a := max 0 (min p.2 1)
    have ha0 : 0 ≤ a := le_max_left _ _
    have ha1 : a ≤ 1 := max_le zero_le_one (min_le_right _ _)
    have eq : ray p = (1-a) • w p.1 + a • z := by change w p.1 + a • (z-w p.1) = _; module
    rw [eq]
    exact hk (hmem p.1) hz (sub_nonneg.mpr ha1) ha0 (by ring)
  let H := F ∘ ray
  have cH : Continuous H := hc.comp_continuous cry hray
  have thin : interior (range H) = ∅ := by
    have hs : range H ⊆ F '' K := by
      rintro _ ⟨p,rfl⟩
      exact ⟨_,hray p,rfl⟩
    exact subset_empty_iff.mp ((interior_mono hs).trans ht.subset)
  have h0 : ∀ᶠ u in 𝓝 x, H (u,0) = (u,b u) ∧ P (u,b u) := by
    filter_upwards [hXv,hw,he,hvt.eventually ha] with u hu hw' hb' hp
    have eq : F (L (v u)) = (u,b u) := Prod.ext hu hb'.symm
    refine ⟨?_,eq ▸ hp⟩
    simpa [H,ray,hw'] using eq
  have near : ∀ᶠ p in 𝓝 (x,(0:ℝ)), AnalyticAt ℝ b (H p).1 := by
    have hbx : AnalyticAt ℝ b (H (x,0)).1 := by rw [h0.self_of_nhds.1]; exact hab
    exact cH.fst.continuousAt.tendsto.eventually hbx.eventually_analyticAt
  obtain ⟨U,hU,V,hV,hsub⟩ := Filter.mem_prod_iff.mp (show {p | AnalyticAt ℝ b (H p).1}
      ∈ 𝓝 x ×ˢ 𝓝 (0:ℝ) by rw [← nhds_prod_eq]; exact near)
  obtain ⟨l,d,hl,hd',hvsub⟩ := interval_in (inter_mem hV (Iio_mem_nhds zero_lt_one))
  have vert : ∀ᶠ u in 𝓝 x, ∃ g : ℝ → ℝ, AnalyticOnNhd ℝ g (Icc 0 d) ∧
      ∀ s ∈ Icc 0 d, g s = (H (u,s)).2 - b (H (u,s)).1 := by
    filter_upwards [hU] with u hu
    obtain ⟨f,hf,hfe⟩ := hline _ (hmem u) _ hz
    have aux (s : ℝ) (hs : s ∈ Icc 0 d) : f s = H (u,s) ∧ AnalyticAt ℝ f s ∧ AnalyticAt ℝ b (f s).1 := by
      have hs' := hvsub (show s ∈ Icc l d from ⟨hl.le.trans hs.1,hs.2⟩)
      have hs1 : s < 1 := hs'.2
      have heq : f s = H (u,s) := by
        rw [hfe s ⟨hs.1,hs1.le⟩]
        simp only [H,Function.comp_apply,ray,min_eq_left hs1.le,max_eq_right hs.1]
      refine ⟨heq,hf s ⟨hs.1,hs1.le⟩,?_⟩
      rw [heq]
      exact hsub (show (u,s) ∈ U ×ˢ V from ⟨hu,hs'.1⟩)
    refine ⟨fun s => (f s).2 - b (f s).1,?_,fun s hs => by simp only [(aux s hs).1]⟩
    intro s hs
    obtain ⟨_,af,ab⟩ := aux s hs
    have af1 : AnalyticAt ℝ (fun v => (f v).1) s := ((ContinuousLinearMap.fst ℝ ℝ ℝ).analyticAt _).comp af
    have af2 : AnalyticAt ℝ (fun v => (f v).2) s := ((ContinuousLinearMap.snd ℝ ℝ ℝ).analyticAt _).comp af
    exact af2.sub (ab.comp (f := fun v => (f v).1) af1)
  have all := horizontal hd' H cH thin b hb (h0.mono (fun _ h => h.1)) vert
  have hright : Tendsto (fun s => (H (x,s)).1) (𝓝[>] (0:ℝ)) (𝓝 x) := by
    have cont : Continuous (fun s => (H (x,s)).1) := cH.fst.comp (continuous_const.prodMk continuous_id)
    have te := (cont.tendsto (0:ℝ)).mono_left (nhdsWithin_le_nhds (s:=Ioi 0))
    rw [h0.self_of_nhds.1] at te
    exact te
  have hx0 : w x = L t := by simpa [hvx] using hw.self_of_nhds
  filter_upwards [self_mem_nhdsWithin,mem_nhdsWithin_of_mem_nhds (Iio_mem_nhds hd'),
    mem_nhdsWithin_of_mem_nhds (Iio_mem_nhds zero_lt_one),
    hright.eventually h0] with s hs hs' hs1 hp
  have hs0 : 0 < s := hs
  have hs1' : s < 1 := hs1
  have obs := hp.2
  rw [← all s ⟨hs0.le,(show s < d from hs').le⟩,Prod.mk.eta] at obs
  simpa only [H,Function.comp_apply,ray,min_eq_left hs1'.le,max_eq_right hs0.le,hx0] using obs

end PhaseScan

open Filter Topology Set

namespace PhaseScan
variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    {K : Set E} {F : E → ℝ × ℝ}

/-- A finite list admits a common center and a common positive reflection
factor, even when the full convex domain has no interior. -/
private theorem finite_center (hk : Convex ℝ K) (hne : K.Nonempty)
    {S : Set E} (hfin : S.Finite) (hs : S ⊆ K) :
    ∃ c ∈ K, ∃ d : ℝ, 0 < d ∧ d ≤ 1 ∧ ∀ y ∈ S, c + d • (c-y) ∈ K := by
  induction S, hfin using Set.Finite.induction_on with
  | empty =>
    obtain ⟨c,hc⟩ := hne
    exact ⟨c,hc,1,zero_lt_one,le_rfl,by simp⟩
  | @insert x S _ _ ih =>
    have hx : x ∈ K := hs (mem_insert _ _)
    obtain ⟨c,hc,d,hd,hd',h⟩ := ih (fun _ hy => hs (mem_insert_of_mem _ hy))
    let mid (p q : E) := (1/2:ℝ) • p + (1/2:ℝ) • q
    have hm (p q : E) (hp : p ∈ K) (hq : q ∈ K) : mid p q ∈ K :=
      hk hp hq (by norm_num) (by norm_num) (by norm_num)
    refine ⟨mid x c,hm x c hx hc,d/4,by positivity,by linarith,?_⟩
    intro y hy
    rcases mem_insert_iff.mp hy with rfl|hy
    · rw [show mid y c + (d/4) • (mid y c-y) =
          (1/2-d/8) • y + (1/2+d/8) • c by unfold mid; module]
      exact hk hx hc (by linarith) (by linarith) (by ring)
    · let p := (1/2+d/4) • x + (1/2-d/4) • c
      have hp : p ∈ K := hk hx hc (by linarith) (by linarith) (by ring)
      rw [show mid x c + (d/4) • (mid x c-y) =
          mid (mid x (c + d • (c-y))) p by unfold p mid; module]
      exact hm _ _ (hm _ _ hx (h _ hy)) hp

private def shrinkToward (c : E) (a : ℝ) (p : E) := (1-a) • p + a • c

private theorem prolong (hk : Convex ℝ K) {c : E} (hc : c ∈ K)
    {d a : ℝ} (hd : 0 < d) (hd' : d ≤ 1) (ha : a ∈ Ioo (0:ℝ) 1)
    {x y : E} (hx : x ∈ K) (hy : c + d • (c-y) ∈ K) :
    shrinkToward c a x + (a*d/2) • (shrinkToward c a x - shrinkToward c a y) ∈ K := by
  let p := d • x + (1-d) • c
  have hp : p ∈ K := hk hx hc hd.le (sub_nonneg.mpr hd') (by ring)
  let q := (1/2:ℝ) • p + (1/2:ℝ) • (c + d • (c-y))
  have hq : q ∈ K := hk hp hy (by norm_num) (by norm_num) (by norm_num)
  have keep (u v : E) (hu : u ∈ K) (hv : v ∈ K) : shrinkToward v a u ∈ K :=
    hk hu hv (sub_nonneg.mpr ha.2.le) ha.1.le (by ring)
  rw [show shrinkToward c a x + (a*d/2) • (shrinkToward c a x - shrinkToward c a y) =
      shrinkToward (shrinkToward c a q) a x by unfold shrinkToward q p; module]
  exact keep _ _ hx (keep _ _ hq hc)

private theorem prolonged_analytic
    (ha : ∀ x ∈ K, ∀ y ∈ K, AnalyticOnNhd ℝ (fun s : ℝ => F (x + s • (y-x))) (Ioo 0 1))
    {x y : E} {r : ℝ} (hr : 0 < r)
    (hx : x + r • (x-y) ∈ K) (hy : y + r • (y-x) ∈ K) :
    AnalyticOnNhd ℝ (fun s : ℝ => F (x + s • (y-x))) (Icc 0 1) := by
  let f := fun t : ℝ => (t+r)/(1+2*r)
  have hp : 0 < 1 + 2*r := by positivity
  let u := x + r • (x-y)
  let v := y + r • (y-x)
  have hid (t : ℝ) : u + f t • (v-u) = x + t • (y-x) := by
    rw [show v-u = (1+2*r) • (y-x) by unfold v u; module, ← mul_smul]
    unfold f
    rw [div_mul_cancel₀ _ hp.ne']
    unfold u
    module
  intro t ht
  have hft : f t ∈ Ioo (0:ℝ) 1 :=
    ⟨div_pos (add_pos_of_nonneg_of_pos ht.1 hr) hp,
      (div_lt_one hp).mpr (by linarith [ht.2])⟩
  have hf : AnalyticAt ℝ f t := (analyticAt_id.add analyticAt_const).div_const
  have hw : AnalyticAt ℝ (fun s : ℝ => F (u + s • (v-u))) (f t) := ha _ hx _ hy _ hft
  exact (hw.comp (f:=f) hf).congr (Eventually.of_forall fun s => congrArg F (hid s))

private theorem shrink_hull {S : Set E} (hs : S.Finite) (hsub : S ⊆ K)
    (hk : Convex ℝ K) (hne : K.Nonempty) :
    ∃ c ∈ K, ∀ a ∈ Ioo (0:ℝ) 1, ∃ P : Set E, P ⊆ K ∧ IsCompact P ∧ Convex ℝ P ∧
      shrinkToward c a '' S ⊆ P ∧
      ∀ x ∈ P, ∀ y ∈ P, ∃ r : ℝ, 0 < r ∧ x + r • (x-y) ∈ K ∧ y + r • (y-x) ∈ K := by
  obtain ⟨c,hc,d,hd,hd',h⟩ := finite_center hk hne hs hsub
  let Q := convexHull ℝ S
  have cq : Convex ℝ Q := convex_convexHull ℝ S
  have sq : Q ⊆ K := convexHull_min hsub hk
  have refl : Q ⊆ {y | c + d • (c-y) ∈ K} := by
    apply convexHull_min (fun y hy => h y hy)
    intro x hx y hy a b ha hb he
    change c + d • (c-(a • x + b • y)) ∈ K
    have aux : a • c + b • c = c := by rw [← add_smul,he,one_smul]
    have eq : c + d • (c-(a • x + b • y)) =
        a • (c + d • (c-x)) + b • (c + d • (c-y)) := by
      calc
        _ = (a • c + b • c) + d • ((a • c + b • c)-(a • x + b • y)) := by rw [aux]
        _ = _ := by module
    rw [eq]
    exact hk (show c + d • (c-x) ∈ K from hx) (show c + d • (c-y) ∈ K from hy) ha hb he
  refine ⟨c,hc,?_⟩
  intro a ha
  let P := shrinkToward c a '' Q
  have cp : Continuous (shrinkToward c a) := by unfold shrinkToward; fun_prop
  refine ⟨P, ?_,(hs.isCompact_convexHull ℝ).image cp,?_,image_mono (subset_convexHull ℝ S),?_⟩
  · rintro _ ⟨x,hx,rfl⟩
    exact hk (sq hx) hc (sub_nonneg.mpr ha.2.le) ha.1.le (by ring)
  · have eq : shrinkToward c a = ⇑(AffineMap.homothety c (1-a)) := by
      funext x
      rw [AffineMap.homothety_apply]
      change (1-a) • x + a • c = (1-a) • (x-c) + c
      module
    unfold P
    rw [eq]
    exact cq.affine_image _
  · rintro _ ⟨x,hx,rfl⟩ _ ⟨y,hy,rfl⟩
    exact ⟨a*d/2,div_pos (mul_pos ha.1 hd) (by norm_num),
      prolong hk hc hd hd' ha (sq hx) (refl hy),prolong hk hc hd hd' ha (sq hy) (refl hx)⟩

private def Hit (K : Set E) (F : E → ℝ × ℝ) : Set ((E × E) × E) :=
  {p | p.1 ∈ K ×ˢ K ∧ p.2 ∈ K ∧ F p.2 ∈ F '' segment ℝ p.1.1 p.1.2}

private theorem closed_hit (hc : ContinuousOn F K) (hk : Convex ℝ K)
    (hcomp : IsCompact K) : IsClosed (Hit K F) := by
  let C := ((K ×ˢ K) ×ˢ K) ×ˢ Icc (0:ℝ) 1
  have cs : IsCompact C := ((hcomp.prod hcomp).prod hcomp).prod isCompact_Icc
  let M := fun p : ((E × E) × E) × ℝ => p.1.1.1 + p.2 • (p.1.1.2-p.1.1.1)
  let Y := fun p : ((E × E) × E) × ℝ => p.1.2
  have cm : Continuous M := by unfold M; fun_prop
  have cy : Continuous Y := by unfold Y; fun_prop
  have hm : MapsTo M C K := by
    intro p hp
    apply hk.segment_subset hp.1.1.1 hp.1.1.2
    rw [segment_eq_image']
    exact ⟨_,hp.2,rfl⟩
  have hy : MapsTo Y C K := fun _ hp => hp.1.2
  let T := {p | p ∈ C ∧ F (M p) = F (Y p)}
  have ht : IsClosed T := cs.isClosed.isClosed_eq (hc.comp' cm.continuousOn hm)
    (hc.comp' cy.continuousOn hy)
  have eq : Hit K F = Prod.fst '' T := by
    ext q
    constructor
    · rintro ⟨h1,h2,h3⟩
      rw [segment_eq_image'] at h3
      obtain ⟨_,⟨t,ht',rfl⟩,he⟩ := h3
      exact ⟨(q,t),⟨⟨⟨h1,h2⟩,ht'⟩,he⟩,rfl⟩
    · rintro ⟨p,⟨hp,he⟩,rfl⟩
      refine ⟨hp.1.1,hp.1.2,M p,?_,he⟩
      rw [segment_eq_image']
      exact ⟨_,hp.2,rfl⟩
  rw [eq]
  exact ((cs.of_isClosed_subset ht (fun _ h => h.1)).image continuous_fst).isClosed

/-- The local conclusion survives simultaneous contraction of the target
points towards any center, by compactness in the two endpoints and time. -/
private theorem shrink_hits {S : Set E} {c : E}
    (hc : ContinuousOn F K) (hk : Convex ℝ K) (hcomp : IsCompact K)
    (h : ∀ a ∈ Ioo (0:ℝ) 1, ∃ p ∈ K ×ˢ K, ∀ x ∈ S, (p,shrinkToward c a x) ∈ Hit K F) :
    ∃ p ∈ K ×ˢ K, ∀ x ∈ S, (p,x) ∈ Hit K F := by
  let U := Icc (0:ℝ) 1 ×ˢ (K ×ˢ K)
  let T := ⋂ x ∈ S, {p : ℝ × E × E | (p.2,shrinkToward c p.1 x) ∈ Hit K F}
  have ht : IsClosed T := by
    refine isClosed_iInter fun x => isClosed_iInter fun _ => ?_
    have cm : Continuous (fun p : ℝ × E × E => (p.2,shrinkToward c p.1 x)) := by
      unfold shrinkToward; fun_prop
    exact (closed_hit hc hk hcomp).preimage cm
  have hu : IsCompact U := isCompact_Icc.prod (hcomp.prod hcomp)
  have hp : IsClosed (Prod.fst '' (U ∩ T)) := ((hu.inter_right ht).image continuous_fst).isClosed
  have mem : 0 ∈ Prod.fst '' (U ∩ T) := by
    apply hp.mem_of_tendsto (tendsto_id.mono_left (nhdsWithin_le_nhds (s:=Ioi (0:ℝ))))
    filter_upwards [Ioo_mem_nhdsGT (show (0:ℝ) < 1 by norm_num)] with a ha
    obtain ⟨p,hp',hp''⟩ := h a ha
    exact ⟨(a,p),⟨⟨Ioo_subset_Icc_self ha,hp'⟩,mem_iInter₂.mpr hp''⟩,rfl⟩
  obtain ⟨⟨a,p⟩,⟨hu',ht'⟩,he⟩ := mem
  change a = 0 at he
  subst a
  refine ⟨p,hu'.2,fun x hx => ?_⟩
  have hit : (p,shrinkToward c 0 x) ∈ Hit K F := mem_iInter₂.mp ht' x hx
  simpa [shrinkToward] using hit

/-- For compact convex domains, chord existence for maps with analytic
extensions along each closed segment implies chord existence under only
analyticity on the open parts of segments. -/
theorem open_chord_of_closed
    (closed_chord : ∀ S : Set E, ContinuousOn F S → Convex ℝ S →
      (∀ x ∈ S, ∀ y ∈ S, ∃ f : ℝ → ℝ × ℝ, AnalyticOnNhd ℝ f (Icc 0 1) ∧
        ∀ t ∈ Icc (0:ℝ) 1, f t = F (x + t • (y-x))) →
      interior (F '' S) = ∅ → IsCompact S → S.Nonempty →
      ∃ x ∈ S, ∃ y ∈ S, segment ℝ x y ⊆ S ∧ F '' segment ℝ x y = F '' S)
    (hc : ContinuousOn F K) (hk : Convex ℝ K)
    (ha : ∀ x ∈ K, ∀ y ∈ K, AnalyticOnNhd ℝ (fun s : ℝ => F (x + s • (y-x))) (Ioo 0 1))
    (ht : interior (F '' K) = ∅) (hcomp : IsCompact K) (hne : K.Nonempty) :
    ∃ x ∈ K, ∃ y ∈ K, segment ℝ x y ⊆ K ∧ F '' segment ℝ x y = F '' K := by
  classical
  let T := fun u : K => {p : E × E | (p,u.val) ∈ Hit K F}
  have cl : ∀ u, IsClosed (T u) := fun _ => (closed_hit hc hk hcomp).preimage
      (continuous_id.prodMk continuous_const)
  have finite_hits (I : Finset K) : ((K ×ˢ K) ∩ ⋂ u ∈ I, T u).Nonempty := by
    obtain ⟨w,hw⟩ := hne
    let S : Set E := insert w (Subtype.val '' (I : Set K))
    have sf : S.Finite := (I.finite_toSet.image Subtype.val).insert w
    have ss : S ⊆ K := by
      rintro u (rfl | ⟨v,_,rfl⟩)
      · exact hw
      · exact v.property
    obtain ⟨c,_,hs⟩ := shrink_hull sf ss hk ⟨w,hw⟩
    have shr : ∀ a ∈ Ioo (0:ℝ) 1, ∃ p ∈ K ×ˢ K, ∀ x ∈ S, (p,shrinkToward c a x) ∈ Hit K F := by
      intro a ha'
      obtain ⟨P,hp,cp,vp,sp,ep⟩ := hs a ha'
      have hpa : ∀ x ∈ P, ∀ y ∈ P, ∃ f : ℝ → ℝ × ℝ, AnalyticOnNhd ℝ f (Icc 0 1) ∧
          ∀ t ∈ Icc (0:ℝ) 1, f t = F (x + t • (y-x)) := by
        intro x hx y hy
        obtain ⟨r,hr,hx',hy'⟩ := ep x hx y hy
        exact ⟨_,prolonged_analytic ha hr hx' hy',fun _ _ => rfl⟩
      have hpt : interior (F '' P) = ∅ :=
        subset_empty_iff.mp ((interior_mono (image_mono hp)).trans ht.subset)
      have hpn : P.Nonempty := ⟨_,sp ⟨w,mem_insert _ _,rfl⟩⟩
      obtain ⟨x,hx,y,hy,_,he⟩ := closed_chord P (hc.mono hp) vp hpa hpt cp hpn
      refine ⟨(x,y),⟨hp hx,hp hy⟩,?_⟩
      intro u hu
      have mem : shrinkToward c a u ∈ P := sp ⟨u,hu,rfl⟩
      refine ⟨⟨hp hx,hp hy⟩,hp mem,?_⟩
      rw [he]
      exact mem_image_of_mem F mem
    obtain ⟨p,hp,hf⟩ := shrink_hits hc hk hcomp shr
    refine ⟨p,hp,mem_iInter₂.mpr ?_⟩
    intro u hu
    exact hf u.val (mem_insert_of_mem _ ⟨u,hu,rfl⟩)
  obtain ⟨⟨x,y⟩,⟨hx,hy⟩,h⟩ := (hcomp.prod hcomp).inter_iInter_nonempty T cl finite_hits
  have seg : segment ℝ x y ⊆ K := hk.segment_subset hx hy
  refine ⟨x,hx,y,hy,seg,Subset.antisymm (image_mono seg) ?_⟩
  rintro _ ⟨u,hu,rfl⟩
  exact (mem_iInter.mp h ⟨u,hu⟩).2.2

end PhaseScan

namespace PhaseScan
open Set Filter Topology Metric

/-- Every segment admits its own extension, independent of the other
segments and without any assumption on the map outside K. -/
def SegmentAnalytic {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    (F : E → ℝ × ℝ) (K : Set E) : Prop :=
  ∀ x ∈ K, ∀ y ∈ K, ∃ f : ℝ → ℝ × ℝ, AnalyticOnNhd ℝ f (Icc 0 1) ∧
    ∀ s ∈ Icc (0:ℝ) 1, f s = F (x + s • (y-x))

variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
variable {K : Set E} {F : E → ℝ × ℝ}

/-- Local graph transfer, isolated here so its proof and the analytic
continuation from that graph can be checked independently. -/
def RayProperty (F : E → ℝ × ℝ) (K : Set E) : Prop :=
  ∀ {L : ℝ → E} {t : ℝ}, Continuous L → (∀ᶠ u in 𝓝 t, L u ∈ K) →
    AnalyticAt ℝ (fun u => (F (L u)).1) t →
    AnalyticAt ℝ (fun u => (F (L u)).2) t →
    deriv (fun u => (F (L u)).1) t ≠ 0 →
    ∀ {P : ℝ × ℝ → Prop}, (∀ᶠ u in 𝓝 t, P (F (L u))) → ∀ {z : E}, z ∈ K →
      ∀ᶠ s in 𝓝[>] (0:ℝ), P (F (L t + s • (z - L t)))

theorem segment_arc (hc : ContinuousOn F K) (hk : Convex ℝ K)
    (hl : SegmentAnalytic F K) (ray : RayProperty F K)
    (hne : ∃ x y : K, (F x).1 ≠ (F y).1) (p : K) :
    ∃ (b : ℝ → ℝ) (a r : ℝ) (q : ℕ),
      AnalyticOnNhd ℝ b (Ioo (-r) r) ∧ 0 < r ∧ 0 < q ∧ (a = 1 ∨ a = -1) ∧
      (Even q → ¬ ∀ᶠ t in 𝓝 (0 : ℝ), b t = b (-t)) ∧
      ∀ᶠ z : K in 𝓝 p, OnArc b a q r ((F z).1 - (F p).1) (F z).2 := by
  obtain ⟨w, hw⟩ : ∃ w : K, (F w).1 ≠ (F p).1 := by
    obtain ⟨z, z', hz⟩ := hne
    by_cases he : (F z).1 = (F p).1
    · exact ⟨z', fun h => hz (he.trans h.symm)⟩
    · exact ⟨z, he⟩
  let g := fun t : ℝ => (p:E) + t • ((w:E)-p)
  have cg : Continuous g := by unfold g; fun_prop
  have g0 : g 0 = p := by simp [g]
  have g1 : g 1 = w := by simp [g]
  have gm (t : ℝ) (h : t ∈ Icc (0:ℝ) 1) : g t ∈ K := by
    rw [show g t = (1-t) • (p:E) + t • (w:E) by unfold g; module]
    exact hk p.property w.property (sub_nonneg.mpr h.2) h.1 (by ring)
  obtain ⟨f,hf,ef⟩ := hl p p.property w w.property
  have f0 : f 0 = F p := (ef 0 (left_mem_Icc.mpr zero_le_one)).trans (congrArg F g0)
  have f1 : f 1 = F w := (ef 1 (right_mem_Icc.mpr zero_le_one)).trans (congrArg F g1)
  let x := fun t => (f t).1
  let y := fun t => (f t).2
  have hx : AnalyticOnNhd ℝ x (Icc 0 1) :=
    fun t ht => ((ContinuousLinearMap.fst ℝ ℝ ℝ).analyticAt _).comp (hf t ht)
  have hy : AnalyticOnNhd ℝ y (Icc 0 1) :=
    fun t ht => ((ContinuousLinearMap.snd ℝ ℝ ℝ).analyticAt _).comp (hf t ht)
  have hn : x 1 ≠ x 0 := by unfold x; rw [f1,f0]; exact hw
  obtain ⟨b,a,r,q,hb,hr,hq,ha,hasym,harc⟩ :=
    line_arc hx (hy 0 (left_mem_Icc.mpr zero_le_one)) hn
  refine ⟨b,a,r,q,hb,hr,hq,ha,hasym,?_⟩
  have hsmall : ∀ᶠ z in 𝓝[K] (p:E), |(F z).1 - (F p).1| < r^q :=
    ((hc p p.property).fst.sub continuousWithinAt_const).abs.tendsto.eventually_lt_const
      (by simpa using pow_pos hr q)
  obtain ⟨ε,hε,hu⟩ := Metric.mem_nhdsWithin_iff.mp hsmall
  have near : ∀ᶠ t in 𝓝 (0:ℝ), g t ∈ ball (p:E) ε :=
    cg.continuousAt.preimage_mem_nhds (by rw [g0]; exact ball_mem_nhds _ hε)
  have hreg := (regular_on_punctured_line hx hn).filter_mono (nhdsGT_le_nhdsNE 0)
  have hpos : ∀ᶠ t in 𝓝[>] (0:ℝ), t ∈ Ioo (0:ℝ) 1 := Ioo_mem_nhdsGT zero_lt_one
  obtain ⟨t,⟨hxt,hdt⟩,ht,htb,hta⟩ := (hreg.and (hpos.and
    ((near.and (eventually_eventually_nhds.mpr harc)).filter_mono nhdsWithin_le_nhds))).exists
  have htI := Ioo_subset_Icc_self ht
  have hm : ∀ᶠ u in 𝓝 t, u ∈ Icc (0:ℝ) 1 := Icc_mem_nhds ht.1 ht.2
  have ex : x =ᶠ[𝓝 t] (fun u => (F (g u)).1) :=
    hm.mono fun u h => congrArg Prod.fst (ef u h)
  have ey : y =ᶠ[𝓝 t] (fun u => (F (g u)).2) :=
    hm.mono fun u h => congrArg Prod.snd (ef u h)
  let P := fun X : ℝ × ℝ => OnArc b a q r (X.1 - (F p).1) X.2
  have on : ∀ᶠ u in 𝓝 t, P (F (g u)) := by
    filter_upwards [hta,hm] with u ha' hu'
    change OnArc b a q r ((f u).1 - (f 0).1) (f u).2 at ha'
    rw [f0,ef u hu'] at ha'
    exact ha'
  have hdx : deriv (fun u => (F (g u)).1) t ≠ 0 := ex.deriv_eq ▸ hdt
  have htne : (F (g t)).1 ≠ (F p).1 := by
    change (f t).1 ≠ (f 0).1 at hxt
    rw [ef t htI,f0] at hxt
    exact hxt
  filter_upwards [ball_mem_nhds p hε] with z hz
  have hstart := ray cg (hm.mono gm) ((hx t htI).congr ex) ((hy t htI).congr ey) hdx on z.property
  obtain ⟨v,hv,ev⟩ := hl (g t) (gm t htI) z z.property
  let X := fun u => (v u).1 - (F p).1
  let Y := fun u => (v u).2
  have hX : AnalyticOnNhd ℝ X (Icc 0 1) :=
    fun u h => (((ContinuousLinearMap.fst ℝ ℝ ℝ).analyticAt _).comp (hv u h)).sub analyticAt_const
  have hY : AnalyticOnNhd ℝ Y (Icc 0 1) :=
    fun u h => ((ContinuousLinearMap.snd ℝ ℝ ℝ).analyticAt _).comp (hv u h)
  have hbound : ∀ u ∈ Icc (0:ℝ) 1, |X u| < r ^ q := by
    intro u h
    unfold X
    rw [ev u h]
    apply hu
    rw [show g t + u • ((z:E)-g t) = (1-u) • g t + u • (z:E) by module]
    exact ((convex_ball (p:E) ε).inter hk)
      ⟨htb,gm t htI⟩ ⟨hz,z.property⟩ (sub_nonneg.mpr h.2) h.1 (by ring)
  have hinit : ∀ᶠ u in 𝓝[>] (0:ℝ), OnArc b a q r (X u) (Y u) := by
    filter_upwards [hstart,hpos] with u hu' h
    unfold X Y
    rw [ev u (Ioo_subset_Icc_self h)]
    exact hu'
  have hx0 : X 0 ≠ 0 := by
    unfold X
    rw [ev _ (left_mem_Icc.mpr zero_le_one), zero_smul, add_zero]
    exact sub_ne_zero.mpr htne
  have result := propagate_segment hX hY hb hr hq ha hasym hbound hinit hx0
  unfold X Y at result
  rw [ev _ (right_mem_Icc.mpr zero_le_one), one_smul, show g t + ((z:E) - g t) = z by abel] at result
  exact result

end PhaseScan

namespace PhaseScan
open Filter Set Topology Metric

variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
variable {K : Set E} {F : E → ℝ × ℝ}

private theorem no_flat_segment (hk : Convex ℝ K) (hl : SegmentAnalytic F K)
    (hne : ∃ x y : K, (F x).1 ≠ (F y).1) (p : K)
    (h : (fun z : K => F z) =ᶠ[𝓝 p] (fun _ => F p)) : False := by
  have all (q : K) : F q = F p := by
    obtain ⟨v,hv,ev⟩ := hl p p.property q q.property
    let g := fun t : ℝ => (p:E) + t • ((q:E)-p)
    have g0 : g 0 = p := by simp [g]
    have g1 : g 1 = q := by simp [g]
    have cg : Continuous g := by unfold g; fun_prop
    have near : Tendsto g (𝓝 0) (𝓝 (p:E)) := by
      simpa only [g0] using cg.tendsto (0:ℝ)
    obtain ⟨ε,hε,hball⟩ := Metric.mem_nhds_iff.mp h
    have he : ∀ᶠ t in 𝓝[>] (0:ℝ), v t = F p := by
      filter_upwards [Ioo_mem_nhdsGT zero_lt_one,
        (near.eventually (ball_mem_nhds _ hε)).filter_mono nhdsWithin_le_nhds]
        with t ht hd
      have hI := Ioo_subset_Icc_self ht
      have hm : g t ∈ K := hk.add_smul_sub_mem p.property q.property hI
      exact (ev t hI).trans (hball (show (⟨g t,hm⟩ : K) ∈ ball p ε from hd))
    have ho := hv.eqOn_of_preconnected_of_frequently_eq
      (g := fun _ => F p) (fun _ _ => analyticAt_const) isPreconnected_Icc
      (left_mem_Icc.mpr zero_le_one) (he.frequently.filter_mono (nhdsGT_le_nhdsNE 0))
    have e1 := ev 1 (right_mem_Icc.mpr zero_le_one)
    exact (congrArg F g1).symm.trans (e1.symm.trans (ho (right_mem_Icc.mpr zero_le_one)))
  obtain ⟨x,y,hxy⟩ := hne
  exact hxy (congrArg Prod.fst ((all x).trans (all y).symm))

/-- A segmentwise analytic map on a convex set admits a continuous scalar
coordinate there. No extension to an ambient neighborhood is needed. -/
theorem segment_factor (hc : ContinuousOn F K) (hk : Convex ℝ K)
    (hl : SegmentAnalytic F K) (ht : interior (F '' K) = ∅) :
    ∃ g : K → ℝ, Continuous g ∧ Traces g (fun p => F p) ∧
      ((∃ x y : K, (F x).1 ≠ (F y).1) → ∀ x : K,
        ∀ᶠ y : K in 𝓝 x, |g y - g x| = |(F y).1 - (F x).1|) := by
  classical
  let T := fun p : K => F p
  have co : Continuous T := hc.domRestrict
  let _ : PreconnectedSpace K := isPreconnected_iff_preconnectedSpace.mp hk.isPreconnected
  have hp : ∀ p : K, ∀ r : ℝ, ∀ q : K, ∀ s : ℝ,
      IsPreconnected (ball p r ∩ ball q s) := by
    intro p r q s
    apply IsInducing.subtypeVal.isPreconnected_image.mp
    have he : Subtype.val '' (ball p r ∩ ball q s) =
        (ball (p:E) r ∩ ball (q:E) s) ∩ K := by
      ext x
      exact ⟨by rintro ⟨z,hz,rfl⟩; exact ⟨hz,z.property⟩,
        fun hx => ⟨⟨x,hx.2⟩,hx.1,rfl⟩⟩
    rw [he]
    exact (((convex_ball _ _).inter (convex_ball _ _)).inter hk).isPreconnected
  have contract : (∃ x y, (T x).1 ≠ (T y).1) → ∃ (o : K) (H : C(unitInterval × K, K)),
      (∀ x, H (0,x) = o) ∧ (∀ x, H (1,x) = x) := by
    rintro ⟨o,_,_⟩
    let H : C(unitInterval × K, K) := ⟨fun u =>
        ⟨(o:E) + (u.1:ℝ) • ((u.2:E)-o),hk.add_smul_sub_mem o.property u.2.property u.1.property⟩,
      by fun_prop⟩
    refine ⟨o,H,?_,?_⟩
    · intro x
      apply Subtype.ext
      change (o:E) + (0:ℝ) • ((x:E)-o) = o
      simp
    · intro x
      apply Subtype.ext
      change (o:E) + (1:ℝ) • ((x:E)-o) = x
      simp
  have ray : RayProperty F K := by
    intro L t hL hm hx hy hd P ha z hz
    exact regular_ray hc ht hk hl hL hm hx hy hd ha hz
  exact relative_factor co isPreconnected_univ hp contract
    (no_flat_segment hk hl) (segment_arc hc hk hl ray)

theorem segment_lift (hc : ContinuousOn F K) (hk : Convex ℝ K)
    (hl : SegmentAnalytic F K) (ht : interior (F '' K) = ∅) :
    ∃ g : E → ℝ, ContinuousOn g K ∧
      ∀ x ∈ K, ∀ y ∈ K, g x = g y → F x = F y := by
  classical
  obtain ⟨g,hg,⟨Q,hQ,_,_⟩,_⟩ := segment_factor hc hk hl ht
  let f := fun x : E => if h : x ∈ K then g ⟨x,h⟩ else (0:ℝ)
  have hf (x : E) (hx : x ∈ K) : f x = g ⟨x,hx⟩ := dif_pos hx
  refine ⟨f,continuousOn_iff_continuous_domRestrict.mpr ?_,?_⟩
  · have eq : K.domRestrict f = g := funext fun x => hf x x.property
    rw [eq]
    exact hg
  · intro x hx y hy ee
    rw [hf x hx,hf y hy] at ee
    exact (hQ ⟨x,hx⟩).trans ((congrArg Q ee).trans (hQ ⟨y,hy⟩).symm)

theorem segment_compression (hc : ContinuousOn F K) (hk : Convex ℝ K)
    (hl : SegmentAnalytic F K) (ht : interior (F '' K) = ∅)
    (hK : IsCompact K) (hne : K.Nonempty) :
    ∃ x ∈ K, ∃ y ∈ K, segment ℝ x y ⊆ K ∧ F '' segment ℝ x y = F '' K := by
  obtain ⟨g,hg,he⟩ := segment_lift hc hk hl ht
  obtain ⟨x,hx,hlo⟩ := hK.exists_isMinOn hne hg
  obtain ⟨y,hy,hhi⟩ := hK.exists_isMaxOn hne hg
  exact ⟨x,hx,y,hy,segment_of_extrema hk hg he hx hy (fun _ h => hlo h) (fun _ h => hhi h)⟩

/-- Compact chord theorem under open-segment analyticity alone.
No joint analyticity, relative interior, finite dimension or completeness
assumption. The values of F outside K do not enter any hypothesis. -/
theorem open_segment_compression (hc : ContinuousOn F K) (hk : Convex ℝ K)
    (ha : ∀ x ∈ K, ∀ y ∈ K, AnalyticOnNhd ℝ (fun s : ℝ => F (x + s • (y-x))) (Ioo 0 1))
    (ht : interior (F '' K) = ∅) (hcomp : IsCompact K) (hne : K.Nonempty) :
    ∃ x ∈ K, ∃ y ∈ K, segment ℝ x y ⊆ K ∧ F '' segment ℝ x y = F '' K :=
  open_chord_of_closed (fun S hS hv hA => segment_compression (K:=S) hS hv hA)
    hc hk ha ht hcomp hne

end PhaseScan

#print axioms PhaseScan.rectangle_hit
#print axioms PhaseScan.regular_ray
#print axioms PhaseScan.open_chord_of_closed
#print axioms PhaseScan.segment_arc
#print axioms PhaseScan.segment_factor
#print axioms PhaseScan.segment_lift
#print axioms PhaseScan.segment_compression
#print axioms PhaseScan.open_segment_compression
