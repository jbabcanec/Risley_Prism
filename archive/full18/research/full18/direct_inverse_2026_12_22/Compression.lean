import Mathlib.Analysis.Calculus.InverseFunctionTheorem.ContDiff
import Mathlib.Analysis.Calculus.InverseFunctionTheorem.Analytic
import Mathlib.Analysis.Calculus.InverseFunctionTheorem.Deriv
import Mathlib.Analysis.Calculus.MeanValue
import Mathlib.Analysis.Analytic.IsolatedZeros
import Mathlib.Analysis.Convex.Contractible
import Mathlib.Analysis.Convex.Intrinsic
import Mathlib.Analysis.InnerProductSpace.Projection.Minimal
import Mathlib.Analysis.SpecialFunctions.Complex.Analytic
import Mathlib.Analysis.SpecialFunctions.Complex.LogDeriv
import Mathlib.Analysis.SpecialFunctions.Pow.Deriv
import Mathlib.Analysis.Complex.CoveringMap
import Mathlib.Topology.Covering.AddCircle
import Mathlib.Topology.Homotopy.Lifting
import Mathlib.Topology.FiberBundle.Basic
import Mathlib.Tactic.LinearCombination
import Mathlib.Tactic.Module
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Abel
import Mathlib.Tactic.NormNum


/-!
Geometric compression of thin analytic images. See RealCompression.md.
The main results are regular_compression and angular_compression.
SingularCompression.lean imports these results and proves the general
singular case without the extra premise of compression_from_normalization.
-/

namespace PhaseScan

open Filter Set Topology

variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]

/-- The planar determinant of the two directional derivatives. -/
noncomputable def planeMinor (F : E → ℝ × ℝ) (u v x : E) : ℝ :=
  (fderiv ℝ F x u).1 * (fderiv ℝ F x v).2 -
  (fderiv ℝ F x u).2 * (fderiv ℝ F x v).1

private theorem surj_of_det_ne_zero (L : E →L[ℝ] ℝ × ℝ) (u v : E)
    (hd : (L u).1 * (L v).2 - (L u).2 * (L v).1 ≠ 0) :
    Function.Surjective L := by
  rintro ⟨a,b⟩
  refine ⟨((a * (L v).2 - b * (L v).1) /
      ((L u).1 * (L v).2 - (L u).2 * (L v).1)) • u +
    ((b * (L u).1 - a * (L u).2) /
      ((L u).1 * (L v).2 - (L u).2 * (L v).1)) • v, ?_⟩
  rw [map_add, map_smul, map_smul]
  apply Prod.ext <;> simp <;>
    rw [div_mul_eq_mul_div, div_mul_eq_mul_div, ← add_div, div_eq_iff hd] <;> ring

variable {F : E → ℝ × ℝ} {B U : Set E}

theorem planeMinor_analytic (hF : AnalyticOnNhd ℝ F U) (u v : E) :
    AnalyticOnNhd ℝ (planeMinor F u v) U := by
  intro x hx
  have heval (w : E) : AnalyticAt ℝ (fun y => fderiv ℝ F y w) x :=
    ((ContinuousLinearMap.apply ℝ (ℝ × ℝ) w).analyticAt _).comp (hF x hx).fderiv
  have hfst (w : E) : AnalyticAt ℝ (fun y => (fderiv ℝ F y w).1) x :=
    ((ContinuousLinearMap.fst ℝ ℝ ℝ).analyticAt _).comp (heval w)
  have hsnd (w : E) : AnalyticAt ℝ (fun y => (fderiv ℝ F y w).2) x :=
    ((ContinuousLinearMap.snd ℝ ℝ ℝ).analyticAt _).comp (heval w)
  exact ((hfst u).mul (hsnd v)).sub ((hsnd u).mul (hfst v))

variable [CompleteSpace E]

/-- Empty interior of the observed image forces every two-direction
Jacobian minor to vanish on the whole connected analytic domain. -/
theorem planeMinor_zero (hF : AnalyticOnNhd ℝ F U) (hU : IsPreconnected U)
    (hBU : B ⊆ U) (hB : (interior B).Nonempty) (hthin : interior (F '' B) = ∅)
    (u v : E) : EqOn (planeMinor F u v) 0 U := by
  obtain ⟨x, hx⟩ := hB
  apply (planeMinor_analytic hF u v).eqOn_zero_of_preconnected_of_eventuallyEq_zero
    hU (hBU (interior_subset hx))
  filter_upwards [isOpen_interior.mem_nhds hx] with y hy
  change planeMinor F u v y = 0
  by_contra h
  have hsurj := surj_of_det_ne_zero (fderiv ℝ F y) u v h
  have hmap := (hF y (hBU (interior_subset hy))).hasStrictFDerivAt.map_nhds_eq_of_surj
    (LinearMap.range_eq_top.mpr hsurj)
  have hmem : F '' B ∈ 𝓝 (F y) := by
    rw [← hmap]
    exact Filter.image_mem_map (mem_interior_iff_mem_nhds.mp hy)
  have hi := mem_interior_iff_mem_nhds.mpr hmem
  rw [hthin] at hi
  exact hi

/-- The differential is nowhere onto the plane, including at points
outside the observation set. -/
theorem derivative_not_surjective (hF : AnalyticOnNhd ℝ F U) (hU : IsPreconnected U)
    (hBU : B ⊆ U) (hB : (interior B).Nonempty) (hthin : interior (F '' B) = ∅)
    {x : E} (hx : x ∈ U) : ¬Function.Surjective (fderiv ℝ F x) := by
  intro h
  obtain ⟨u, hu⟩ := h (1,0)
  obtain ⟨v, hv⟩ := h (0,1)
  have heq := planeMinor_zero hF hU hBU hB hthin u v hx
  simp [planeMinor, hu, hv] at heq

/-- The image of the real differential has dimension at most one. -/
theorem derivative_rank_le_one (hF : AnalyticOnNhd ℝ F U) (hU : IsPreconnected U)
    (hBU : B ⊆ U) (hB : (interior B).Nonempty) (hthin : interior (F '' B) = ∅)
    {x : E} (hx : x ∈ U) :
    Module.finrank ℝ (LinearMap.range (fderiv ℝ F x).toLinearMap) ≤ 1 := by
  have hne : LinearMap.range (fderiv ℝ F x).toLinearMap ≠ ⊤ := fun h =>
    derivative_not_surjective hF hU hBU hB hthin hx (LinearMap.range_eq_top.mp h)
  have hlt := Submodule.finrank_lt hne
  rw [Module.finrank_prod, Module.finrank_self] at hlt
  exact Nat.le_of_lt_succ hlt

end PhaseScan

namespace PhaseScan

open Filter Set Topology Metric

variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]

private theorem line_constant {Z : E → ℝ} {p q : E} {S : Set E}
    (hc : Convex ℝ S) (hp : p ∈ S) (hq : q ∈ S)
    (h : ∀ z ∈ S, DifferentiableAt ℝ Z z ∧ fderiv ℝ Z z (q-p) = 0) :
    Z p = Z q := by
  let c := fun t : ℝ => p + t • (q-p)
  have hm (t : ℝ) (ht : t ∈ Icc (0 : ℝ) 1) : c t ∈ S := by
    have he : c t = (1 - t) • p + t • q := by
      dsimp [c]
      module
    rw [he]
    exact hc hp hq (sub_nonneg.mpr ht.2) ht.1 (by ring)
  have hd (t : ℝ) (ht : t ∈ Icc (0 : ℝ) 1) : HasDerivAt (Z ∘ c) 0 t := by
    have hdc : HasDerivAt c (q-p) t := by
      simpa [c] using ((hasDerivAt_id' t).smul_const (q-p)).const_add p
    obtain ⟨hdz, hz⟩ := h (c t) (hm t ht)
    rw [← hz]
    exact hdz.hasFDerivAt.comp_hasDerivAt t hdc
  have hle := (convex_Icc (0 : ℝ) 1).norm_image_sub_le_of_norm_hasDerivWithin_le
    (f := Z ∘ c) (f' := fun _ => 0) (C := 0)
    (fun t ht => (hd t ht).hasDerivWithinAt) (by simp)
    (left_mem_Icc.mpr zero_le_one) (right_mem_Icc.mpr zero_le_one)
  simpa [c, sub_eq_zero, eq_comm] using hle

variable [CompleteSpace E]

/-- At a regular point of X, vanishing two-direction Jacobian minors
force Y to be constant on each local fiber of X. -/
theorem local_graph {X Y : E → ℝ} {a v : E}
    (hX : ContDiffAt ℝ 1 X a) (hY : ContDiffAt ℝ 1 Y a)
    (hv : fderiv ℝ X a v ≠ 0)
    (hrank : ∀ᶠ p in 𝓝 a, ∀ u w : E,
      fderiv ℝ X p u * fderiv ℝ Y p w - fderiv ℝ Y p u * fderiv ℝ X p w = 0) :
    ∃ S ∈ 𝓝 a, ∀ p ∈ S, ∀ q ∈ S, X p = X q → Y p = Y q := by
  let ℓ := fderiv ℝ X a
  let w := (ℓ v)⁻¹ • v
  have hw : ℓ w = 1 := by
    rw [show w = (ℓ v)⁻¹ • v from rfl, map_smul, smul_eq_mul]
    exact inv_mul_cancel₀ hv
  let H := fun p : E => p + (X p - ℓ p) • w
  have hs (p : E) : ℓ (H p) = X p := by
    simp [H, map_add, map_smul, hw]
  have hH : ContDiffAt ℝ 1 H a :=
    contDiffAt_id.add ((hX.sub ℓ.contDiff.contDiffAt).smul contDiffAt_const)
  have dH : HasFDerivAt H (ContinuousLinearEquiv.refl ℝ E : E →L[ℝ] E) a := by
    have hd := (hasFDerivAt_id (𝕜 := ℝ) a).add
      (((hX.differentiableAt (by simp)).hasFDerivAt.sub ℓ.hasFDerivAt).smul_const w)
    simp [ℓ] at hd
    exact hd
  have hstrict := hH.hasStrictFDerivAt' dH (by simp)
  let J := hH.localInverse dH (by simp)
  have hJ : ContDiffAt ℝ 1 J (H a) := hH.to_localInverse dH (by simp)
  have hleft : ∀ᶠ p in 𝓝 a, J (H p) = p := hstrict.eventually_left_inverse
  have hright : ∀ᶠ y in 𝓝 (H a), H (J y) = y := hstrict.eventually_right_inverse
  have ht : Tendsto J (𝓝 (H a)) (𝓝 a) := hstrict.localInverse_tendsto
  have hxj : (X ∘ J) =ᶠ[𝓝 (H a)] ⇑ℓ := by
    filter_upwards [hright] with y hy
    exact (hs (J y)).symm.trans (congrArg ℓ hy)
  let Z := Y ∘ J
  have hg : ∀ᶠ y in 𝓝 (H a), DifferentiableAt ℝ Z y ∧
      ∀ u : E, ℓ u = 0 → fderiv ℝ Z y u = 0 := by
    filter_upwards [eventually_eventually_nhds.mpr hxj, hJ.eventually (by simp),
      ht.eventually (hX.eventually (by simp)), ht.eventually (hY.eventually (by simp)),
      ht.eventually hrank] with y hxy hj hx hy hm
    have dj := (hj.differentiableAt (by simp)).hasFDerivAt
    have dx := (hx.differentiableAt (by simp)).hasFDerivAt.comp y dj
    have dy := (hy.differentiableAt (by simp)).hasFDerivAt.comp y dj
    have he : (fderiv ℝ X (J y)).comp (fderiv ℝ J y) = ℓ :=
      (dx.congr_of_eventuallyEq (Filter.EventuallyEq.symm hxy)).unique ℓ.hasFDerivAt
    have hdx (u : E) : fderiv ℝ X (J y) (fderiv ℝ J y u) = ℓ u :=
      DFunLike.congr_fun he u
    refine ⟨dy.differentiableAt, ?_⟩
    intro u hu
    have h := hm (fderiv ℝ J y w) (fderiv ℝ J y u)
    rw [hdx, hw, hdx, hu, one_mul, mul_zero, sub_zero] at h
    unfold Z
    rw [dy.fderiv]
    exact h
  obtain ⟨r, hr, hb⟩ := Metric.mem_nhds_iff.mp hg
  have hn : ∀ᶠ p in 𝓝 a, J (H p) = p ∧ H p ∈ ball (H a) r :=
    hleft.and (hH.continuousAt.preimage_mem_nhds (ball_mem_nhds _ hr))
  refine ⟨{p | J (H p) = p ∧ H p ∈ ball (H a) r}, hn, ?_⟩
  intro p hp q hq he
  have hzero : ℓ (H q - H p) = 0 := by rw [map_sub, hs, hs, he, sub_self]
  have h := line_constant (Z := Z) (convex_ball (H a) r) hp.2 hq.2
    (fun y hy => ⟨(hb hy).1, (hb hy).2 _ hzero⟩)
  simpa only [Z, Function.comp_apply, hp.1, hq.1] using h

/-- The graph function is analytic. It suffices to check it on a line
along which X is a local analytic coordinate. -/
theorem local_analytic_graph {X Y : E → ℝ} {a v : E}
    (hX : AnalyticAt ℝ X a) (hY : AnalyticAt ℝ Y a)
    (hv : fderiv ℝ X a v ≠ 0)
    (hrank : ∀ᶠ p in 𝓝 a, ∀ u w : E,
      fderiv ℝ X p u * fderiv ℝ Y p w - fderiv ℝ Y p u * fderiv ℝ X p w = 0) :
    ∃ ψ : ℝ → ℝ, AnalyticAt ℝ ψ (X a) ∧ ∀ᶠ p in 𝓝 a, Y p = ψ (X p) := by
  classical
  obtain ⟨S, hS, hgraph⟩ := local_graph hX.contDiffAt hY.contDiffAt hv hrank
  let ψ : ℝ → ℝ := fun t => if h : ∃ p ∈ S, X p = t then Y h.choose else 0
  have heq : ∀ᶠ p in 𝓝 a, Y p = ψ (X p) := by
    filter_upwards [hS] with p hp
    have he : ∃ p' ∈ S, X p' = X p := ⟨p, hp, rfl⟩
    dsimp only [ψ]
    rw [dif_pos he]
    exact hgraph p hp _ he.choose_spec.1 he.choose_spec.2.symm
  refine ⟨ψ, ?_, heq⟩
  let c : ℝ → E := fun t => a + t • v
  have hc : AnalyticAt ℝ c 0 :=
    analyticAt_const.add (analyticAt_id.smul analyticAt_const)
  have hc0 : c 0 = a := by simp [c]
  have hdc : HasDerivAt c v 0 := by
    simpa [c] using ((hasDerivAt_id' (0 : ℝ)).smul_const v).const_add a
  have ha : AnalyticAt ℝ X (c 0) := by rw [hc0]; exact hX
  have hb : AnalyticAt ℝ Y (c 0) := by rw [hc0]; exact hY
  have hne : deriv (X ∘ c) 0 ≠ 0 := by
    rw [(ha.differentiableAt.hasFDerivAt.comp_hasDerivAt 0 hdc).deriv, hc0]
    exact hv
  rw [← hc0]
  apply (analyticAt_comp_iff_of_deriv_ne_zero (g := ψ) (ha.comp hc) hne).mp
  have ht : Tendsto c (𝓝 0) (𝓝 a) := by rw [← hc0]; exact hc.continuousAt
  exact (hb.comp hc).congr (show (Y ∘ c) =ᶠ[𝓝 0] ψ ∘ X ∘ c from ht.eventually heq)

/-- Vector form of the graph theorem, with the determinant hypothesis
written directly in terms of the differential of the plane map. -/
theorem plane_local_graph {F : E → ℝ × ℝ} {a v : E}
    (hF : AnalyticAt ℝ F a) (hv : (fderiv ℝ F a v).1 ≠ 0)
    (hrank : ∀ᶠ p in 𝓝 a, ∀ u w : E,
      (fderiv ℝ F p u).1 * (fderiv ℝ F p w).2 -
      (fderiv ℝ F p u).2 * (fderiv ℝ F p w).1 = 0) :
    ∃ ψ : ℝ → ℝ, AnalyticAt ℝ ψ (F a).1 ∧ ∀ᶠ p in 𝓝 a, (F p).2 = ψ (F p).1 := by
  let X := fun x => (F x).1
  let Y := fun x => (F x).2
  have hx : AnalyticAt ℝ X a := ((ContinuousLinearMap.fst ℝ ℝ ℝ).analyticAt _).comp hF
  have hy : AnalyticAt ℝ Y a := ((ContinuousLinearMap.snd ℝ ℝ ℝ).analyticAt _).comp hF
  apply local_analytic_graph (v := v) hx hy
  · unfold X
    rw [hF.differentiableAt.hasFDerivAt.fst.fderiv]
    exact hv
  · filter_upwards [hrank, hF.eventually_analyticAt] with p hp hd
    have df := hd.differentiableAt.hasFDerivAt
    unfold X Y
    rw [df.fst.fderiv, df.snd.fderiv]
    exact hp

end PhaseScan

namespace PhaseScan

open Filter Set Topology
variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] [CompleteSpace E]

/-- A thin image on one observation set forces local graph structure
at every point in the domain where the first coordinate is regular. -/
theorem thin_image_local_graph {F : E → ℝ × ℝ} {B U : Set E} {a v : E}
    (hF : AnalyticOnNhd ℝ F U) (hU : IsPreconnected U)
    (hBU : B ⊆ U) (hB : (interior B).Nonempty) (hthin : interior (F '' B) = ∅)
    (ha : U ∈ 𝓝 a) (hv : (fderiv ℝ F a v).1 ≠ 0) :
    ∃ S ∈ 𝓝 a, ∀ p ∈ S, ∀ q ∈ S, (F p).1 = (F q).1 → (F p).2 = (F q).2 := by
  let X := fun x => (F x).1
  let Y := fun x => (F x).2
  have hf := hF a (mem_of_mem_nhds ha)
  have hx : AnalyticAt ℝ X a := ((ContinuousLinearMap.fst ℝ ℝ ℝ).analyticAt _).comp hf
  have hy : AnalyticAt ℝ Y a := ((ContinuousLinearMap.snd ℝ ℝ ℝ).analyticAt _).comp hf
  apply local_graph (v := v) hx.contDiffAt hy.contDiffAt
  · unfold X
    rw [hf.differentiableAt.hasFDerivAt.fst.fderiv]
    exact hv
  · filter_upwards [ha] with p hp
    have df := (hF p hp).differentiableAt.hasFDerivAt
    unfold X Y
    rw [df.fst.fderiv, df.snd.fderiv]
    exact fun u w => planeMinor_zero hF hU hBU hB hthin u w hp

/-- Everywhere analytic maps with a thin observed image admit a genuine
analytic graph at each regular first coordinate. The coordinate maps
the neighborhood filter onto the entire real neighborhood filter. -/
theorem global_thin_analytic_graph {F : E → ℝ × ℝ} {B : Set E} {x v : E}
    (hF : AnalyticOnNhd ℝ F Set.univ)
    (hB : (interior B).Nonempty) (hthin : interior (F '' B) = ∅)
    (hv : (fderiv ℝ F x v).1 ≠ 0) :
    (∃ ψ : ℝ → ℝ, AnalyticAt ℝ ψ (F x).1 ∧ ∀ᶠ p in 𝓝 x, (F p).2 = ψ (F p).1) ∧
    Filter.map (fun p => (F p).1) (𝓝 x) = 𝓝 (F x).1 := by
  have hf := hF x (mem_univ x)
  constructor
  · apply plane_local_graph hf hv
    exact Eventually.of_forall fun p u w =>
      planeMinor_zero hF isPreconnected_univ (subset_univ B) hB hthin u w (mem_univ p)
  · let X := fun p => (F p).1
    have hx : AnalyticAt ℝ X x := ((ContinuousLinearMap.fst ℝ ℝ ℝ).analyticAt _).comp hf
    have hn : fderiv ℝ X x v ≠ 0 := by
      unfold X
      rw [hf.differentiableAt.hasFDerivAt.fst.fderiv]
      exact hv
    apply hx.hasStrictFDerivAt.map_nhds_eq_of_surj
    apply LinearMap.range_eq_top.mpr
    intro t
    refine ⟨(t / fderiv ℝ X x v) • v, ?_⟩
    change fderiv ℝ X x ((t / fderiv ℝ X x v) • v) = t
    rw [map_smul, smul_eq_mul, div_mul_cancel₀ _ hn]

end PhaseScan

namespace PhaseScan

open Filter Topology Set Metric

variable {E : Type*} [TopologicalSpace E] {U : Set E} {X Y : E → ℝ}

/-- The same analytic graph represents the two endpoint germs. -/
def JoinedGraphs (X Y : E → ℝ) (p q : E) : Prop :=
  ∃ (I : Set ℝ) (f : ℝ → ℝ), IsOpen I ∧ IsPreconnected I ∧ X p ∈ I ∧ X q ∈ I ∧
    AnalyticOnNhd ℝ f I ∧ (∀ᶠ z in 𝓝 p, Y z = f (X z)) ∧ (∀ᶠ z in 𝓝 q, Y z = f (X z))

/-- Overlapping analytic graphs patch on the entire intersection of two
intervals, even if a level of X is disconnected in the original domain. -/
theorem join_trans {p q r : E}
    (hop : map X (𝓝 q) = 𝓝 (X q)) (hp : ContinuousAt X p) (hr : ContinuousAt X r)
    (h : JoinedGraphs X Y p q) (k : JoinedGraphs X Y q r) :
    JoinedGraphs X Y p r := by
  classical
  obtain ⟨I, f, oi, ci, pi, qi, af, fp, fq⟩ := h
  obtain ⟨J, g, oj, cj, qj, rj, ag, gq, gr⟩ := k
  have he : f =ᶠ[𝓝 (X q)] g := by
    rw [← hop]
    exact eventually_map.mpr (by filter_upwards [fq, gq] with z hz hz'; exact hz.symm.trans hz')
  have hIJ : IsPreconnected (I ∩ J) :=
    (ci.ordConnected.inter cj.ordConnected).isPreconnected
  have hfg : EqOn f g (I ∩ J) := (af.mono inter_subset_left).eqOn_of_preconnected_of_eventuallyEq
    (ag.mono inter_subset_right) hIJ ⟨qi, qj⟩ he
  let w := I.piecewise f g
  have wi : EqOn w f I := I.piecewise_eqOn f g
  have wj : EqOn w g J := by
    intro t ht
    by_cases hi : t ∈ I
    · exact (wi hi).trans (hfg ⟨hi, ht⟩)
    · exact I.piecewise_eq_of_notMem f g hi
  refine ⟨I ∪ J, w, oi.union oj, ci.union (X q) qi qj cj, Or.inl pi, Or.inr rj, ?_, ?_, ?_⟩
  · intro z hz
    rcases hz with hzi | hzj
    · exact (af z hzi).congr (by filter_upwards [oi.eventually_mem hzi] with t ht; exact (wi ht).symm)
    · exact (ag z hzj).congr (by filter_upwards [oj.eventually_mem hzj] with t ht; exact (wj ht).symm)
  · filter_upwards [fp, hp (oi.mem_nhds pi)] with z hz hz'
    exact hz.trans (wi hz').symm
  · filter_upwards [gr, hr (oj.mem_nhds rj)] with z hz hz'
    exact hz.trans (wj hz').symm

theorem global_graph (hu : IsPreconnected U) (hc : ∀ x ∈ U, ContinuousAt X x)
    (hop : ∀ x ∈ U, map X (𝓝 x) = 𝓝 (X x))
    (charts : ∀ x ∈ U, ∃ f : ℝ → ℝ, AnalyticAt ℝ f (X x) ∧ ∀ᶠ z in 𝓝 x, Y z = f (X z))
    {x y : E} (hx : x ∈ U) (hy : y ∈ U) (he : X x = X y) : Y x = Y y := by
  have near : ∀ p ∈ U, ∀ᶠ q in 𝓝[U] p, JoinedGraphs X Y p q := by
    intro p hp
    obtain ⟨f, hf, hloc⟩ := charts p hp
    obtain ⟨ε,hε,ha⟩ := Metric.mem_nhds_iff.mp hf.eventually_analyticAt
    have hb := mem_ball_self (x := X p) hε
    apply eventually_nhdsWithin_of_eventually_nhds
    filter_upwards [eventually_eventually_nhds.mpr hloc, hc p hp (isOpen_ball.mem_nhds hb)]
      with q hq hbq
    exact ⟨ball (X p) ε, f, isOpen_ball, (convex_ball _ _).isPreconnected, hb, hbq,
      fun _ ht => ha ht, hloc, hq⟩
  have trans : ∀ p q r, p ∈ U → q ∈ U → r ∈ U → JoinedGraphs X Y p q →
      JoinedGraphs X Y q r → JoinedGraphs X Y p r :=
    fun p q r hp hq hr => join_trans (hop q hq) (hc p hp) (hc r hr)
  have symm : ∀ p q, p ∈ U → q ∈ U → JoinedGraphs X Y p q → JoinedGraphs X Y q p := by
    rintro p q _ _ ⟨I, f, oi, ci, pi, qi, af, fp, fq⟩
    exact ⟨I, f, oi, ci, qi, pi, af, fq, fp⟩
  obtain ⟨_, f, _, _, _, _, _, hfx, hfy⟩ := hu.induction₂ (JoinedGraphs X Y) near trans symm hx hy
  exact hfx.self_of_nhds.trans ((congrArg f he).trans hfy.self_of_nhds.symm)
end PhaseScan

noncomputable section
open Filter Topology
open scoped ENNReal NNReal
namespace PhaseScan

/-- Taking alternate scalar coefficients preserves a positive convergence
radius. This fact does not require vanishing odd coefficients. -/
theorem even_coeff_radius (p : FormalMultilinearSeries ℝ ℝ ℝ) (hp : 0 < p.radius) :
    0 < (FormalMultilinearSeries.ofScalars ℝ (fun n => p.coeff (2 * n))).radius := by
  obtain ⟨C, r, _, hr, hbound⟩ := p.le_mul_pow_of_radius_pos hp
  let ρ : ℝ≥0 := ⟨(r ^ 2)⁻¹, by positivity⟩
  have hρ : 0 < ρ := by
    change 0 < (r ^ 2)⁻¹
    positivity
  refine (ENNReal.coe_pos.mpr hρ).trans_le (FormalMultilinearSeries.le_radius_of_bound _ C ?_)
  intro n
  rw [FormalMultilinearSeries.ofScalars_norm]
  have hc : ‖p.coeff (2 * n)‖ ≤ ‖p (2 * n)‖ := by
    change ‖p (2 * n) (fun _ => 1)‖ ≤ ‖p (2 * n)‖
    simpa only [norm_one, Finset.prod_const_one, mul_one] using
      (p (2 * n)).le_opNorm (fun _ => (1 : ℝ))
  change ‖p.coeff (2 * n)‖ * ((r ^ 2)⁻¹) ^ n ≤ C
  refine (mul_le_mul_of_nonneg_right (hc.trans (hbound (2 * n))) (by positivity)).trans_eq ?_
  rw [pow_mul, mul_assoc, ← mul_pow, mul_inv_cancel₀ (by positivity), one_pow, mul_one]

/-- The even part of a real analytic germ is an analytic function of
the squared input. The output germ is defined on both sides of zero. -/
theorem even_part_factor {b : ℝ → ℝ} (hb : AnalyticAt ℝ b 0) :
    ∃ B : ℝ → ℝ, AnalyticAt ℝ B 0 ∧
    ∀ᶠ u in 𝓝 (0 : ℝ), (b u + b (-u)) / 2 = B (u ^ 2) := by
  obtain ⟨p, hp⟩ := hb
  let q := FormalMultilinearSeries.ofScalars ℝ (fun n => p.coeff (2 * n))
  have hq : HasFPowerSeriesAt q.sum q 0 :=
    ⟨q.radius, q.hasFPowerSeriesOnBall (even_coeff_radius p hp.radius_pos)⟩
  refine ⟨q.sum, hq.analyticAt, ?_⟩
  have hneg : Tendsto (fun t : ℝ => -t) (𝓝 0) (𝓝 0) := by
    simpa using (continuousAt_neg (x := (0 : ℝ))).tendsto
  have hsq : Tendsto (fun t : ℝ => t ^ 2) (𝓝 0) (𝓝 0) := by
    have ht : Continuous (fun t : ℝ => t ^ 2) := continuous_id.pow 2
    simpa using ht.tendsto 0
  filter_upwards [hp.eventually_hasSum, hneg.eventually hp.eventually_hasSum,
    hsq.eventually hq.eventually_hasSum] with u hu hnu hqu
  simp only [zero_add] at hu hnu hqu
  let f := fun n : ℕ => (1 / 2 : ℝ) * (p n (fun _ => u) + p n (fun _ => -u))
  have hf : HasSum f ((1 / 2 : ℝ) * (b u + b (-u))) := (hu.add hnu).mul_left _
  have he : HasSum (fun n => f (2 * n)) (q.sum (u ^ 2)) := by
    apply hqu.congr_fun
    intro n
    unfold f q
    rw [FormalMultilinearSeries.ofScalars_apply_eq, FormalMultilinearSeries.apply_eq_pow_smul_coeff,
      FormalMultilinearSeries.apply_eq_pow_smul_coeff, (even_two_mul n).neg_pow, pow_mul]
    simp only [smul_eq_mul]
    ring
  have ho : HasSum (fun n => f (2 * n + 1)) 0 := by
    apply hasSum_zero.congr_fun
    intro n
    unfold f
    rw [FormalMultilinearSeries.apply_eq_pow_smul_coeff,
      FormalMultilinearSeries.apply_eq_pow_smul_coeff, (odd_two_mul_add_one n).neg_pow]
    simp
  have huniq := hf.unique (HasSum.even_add_odd (f := f) he ho)
  linarith only [huniq]

theorem even_germ_factor {b : ℝ → ℝ} (hb : AnalyticAt ℝ b 0)
    (hsym : ∀ᶠ u in 𝓝 (0 : ℝ), b u = b (-u)) :
    ∃ B : ℝ → ℝ, AnalyticAt ℝ B 0 ∧ ∀ᶠ u in 𝓝 (0 : ℝ), b u = B (u ^ 2) := by
  obtain ⟨B, hB, he⟩ := even_part_factor hb
  refine ⟨B, hB, ?_⟩
  filter_upwards [hsym, he] with u hu h
  linarith only [hu, h]


end PhaseScan
end

namespace PhaseScan
open Filter Topology

/-- Local surjectivity of an odd power. The root may be required to satisfy
any property holding in a neighborhood of zero. -/
theorem odd_root_near {n : ℕ} (hn : Odd n) {P : ℝ → Prop}
    (hp : ∀ᶠ t in 𝓝 (0 : ℝ), P t) :
    ∀ᶠ u in 𝓝 (0 : ℝ), ∃ t : ℝ, t ^ n = u ∧ P t := by
  obtain ⟨ε, hε, hsmall⟩ := Metric.eventually_nhds_iff.mp hp
  let a := ε / 2
  have ha : 0 < a := half_pos hε
  have hpow : 0 < a ^ n := pow_pos ha n
  have hl : (-a) ^ n < 0 := by rw [hn.neg_pow]; exact neg_neg_of_pos hpow
  filter_upwards [Ioo_mem_nhds hl hpow] with u hu
  have hc : ContinuousOn (fun t : ℝ => t ^ n) (Set.Icc (-a) a) :=
    (continuous_id.pow n).continuousOn
  obtain ⟨t, ht, he⟩ := intermediate_value_Icc (by linarith : -a ≤ a) hc
    (show u ∈ Set.Icc ((-a) ^ n) (a ^ n) from ⟨hu.1.le, hu.2.le⟩)
  refine ⟨t, he, hsmall ?_⟩
  rw [Real.dist_eq, sub_zero]
  exact (abs_le.mpr ht).trans_lt (half_lt_self hε)

/-- Real analytic reparametrizations agreeing on a right germ agree on
the full germ. Positivity keeps both powers based at zero. -/
theorem power_germ_continue {c b : ℝ → ℝ} {Q K : ℕ}
    (hc : AnalyticAt ℝ c 0) (hb : AnalyticAt ℝ b 0) (hQ : 0 < Q) (hK : 0 < K)
    (hr : ∀ᶠ t in 𝓝[>] (0 : ℝ), c (t ^ Q) = b (t ^ K)) :
    ∀ᶠ t in 𝓝 (0 : ℝ), c (t ^ Q) = b (t ^ K) := by
  have hp (n : ℕ) : AnalyticAt ℝ (fun t : ℝ => t ^ n) 0 := analyticAt_id.pow n
  have hl : AnalyticAt ℝ (fun t : ℝ => c (t ^ Q)) 0 :=
    (show AnalyticAt ℝ c ((0 : ℝ) ^ Q) by rwa [zero_pow hQ.ne']).comp
      (f := fun t : ℝ => t ^ Q) (x := (0 : ℝ)) (hp Q)
  have hu : AnalyticAt ℝ (fun t : ℝ => b (t ^ K)) 0 :=
    (show AnalyticAt ℝ b ((0 : ℝ) ^ K) by rwa [zero_pow hK.ne']).comp
      (f := fun t : ℝ => t ^ K) (x := (0 : ℝ)) (hp K)
  exact (hl.eventually_eq_or_eventually_ne hu).resolve_right
    (hr.frequently.filter_mono (nhdsGT_le_nhdsNE _))

/-- An even source exponent paired with an odd branch exponent forces
the whole branch germ to be even. No analyticity is needed in this step. -/
theorem even_branch_of_power {c b : ℝ → ℝ} {Q K : ℕ}
    (hQ : Even Q) (hK : Odd K)
    (h : ∀ᶠ t in 𝓝 (0 : ℝ), c (t ^ Q) = b (t ^ K)) :
    ∀ᶠ u in 𝓝 (0 : ℝ), b u = b (-u) := by
  have hneg : Tendsto (fun t : ℝ => -t) (𝓝 0) (𝓝 0) := by
    simpa using (continuousAt_neg (x := (0 : ℝ))).tendsto
  have hsym : ∀ᶠ t in 𝓝 (0 : ℝ), b (t ^ K) = b (-(t ^ K)) := by
    filter_upwards [h, hneg.eventually h] with t ht hnt
    change c ((-t) ^ Q) = b ((-t) ^ K) at hnt
    rw [hQ.neg_pow, hK.neg_pow] at hnt
    exact ht.symm.trans hnt
  filter_upwards [odd_root_near hK hsym] with u hu
  obtain ⟨t, rfl, he⟩ := hu
  exact he

/-- A non-even branch germ excludes an even first exponent when the
second exponent would be odd. Every sufficiently small signed input
then has a matching root in any prescribed neighborhood of zero. -/
theorem parity_crossing {c b : ℝ → ℝ} {Q K : ℕ}
    (hc : AnalyticAt ℝ c 0) (hb : AnalyticAt ℝ b 0) (hQ : 0 < Q) (hK : 0 < K)
    (hpar : Even Q → Odd K)
    (hasym : Even Q → ¬ (∀ᶠ u in 𝓝 (0 : ℝ), b u = b (-u)))
    (hr : ∀ᶠ t in 𝓝[>] (0 : ℝ), c (t ^ Q) = b (t ^ K)) :
    Odd Q ∧ (∀ᶠ t in 𝓝 (0 : ℝ), c (t ^ Q) = b (t ^ K)) ∧
      ∀ U ∈ 𝓝 (0 : ℝ), ∀ᶠ u in 𝓝 (0 : ℝ), ∃ t ∈ U, t ^ Q = u ∧ c u = b (t ^ K) := by
  have hfull := power_germ_continue hc hb hQ hK hr
  have hodd : Odd Q := Nat.not_even_iff_odd.mp fun he =>
    hasym he (even_branch_of_power he (hpar he) hfull)
  refine ⟨hodd, hfull, ?_⟩
  intro U hU
  have hmem : ∀ᶠ t in 𝓝 (0 : ℝ), t ∈ U := hU
  filter_upwards [odd_root_near hodd (hmem.and hfull)] with u hu
  obtain ⟨t, rfl, ht, he⟩ := hu
  exact ⟨t, ht, rfl, he⟩


end PhaseScan

namespace PhaseScan

open scoped RealInnerProductSpace

section

variable {E Y : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
variable {B C : Set E} {g : E → ℝ} {F : E → Y} {z : E}

/-- A lifted increase of one turn along a segment covers every observed
value, provided that matching phases modulo one have matching observations. -/
theorem winding_cover (hg : ContinuousOn g B)
    (proj : ∀ p ∈ B, ∀ q ∈ B, ∀ n : ℤ, g p = g q + (n : ℝ) → F p = F q)
    {x y : E} (hseg : segment ℝ x y ⊆ B) (hinc : g x + 1 ≤ g y) :
    F '' segment ℝ x y = F '' B := by
  refine Set.Subset.antisymm (Set.image_mono hseg) ?_
  rintro _ ⟨p, hp, rfl⟩
  let n := ⌊g p - g x⌋
  have hlo : (n : ℝ) ≤ g p - g x := Int.floor_le _
  have hhi : g p - g x < (n : ℝ) + 1 := Int.lt_floor_add_one _
  have ht : g p - (n : ℝ) ∈ Set.Icc (g x) (g y) := ⟨by linarith, by linarith⟩
  have hconn : IsPreconnected (segment ℝ x y) := (convex_segment x y).isPreconnected
  obtain ⟨q, hq, he⟩ := hconn.intermediate_value (left_mem_segment ℝ x y)
    (right_mem_segment ℝ x y) (hg.mono hseg) ht
  exact ⟨q, hq, (proj p hp q (hseg hq) n (by linarith)).symm⟩

/-- The continuous correction g − χ reaches a global minimum because every
value has a representative in a compact cell. A displacement z with χ z = 1
from that minimum gives an image-preserving straight scan. -/
theorem winding_upper (χ : E →L[ℝ] ℝ) (hz : χ z = 1)
    (line : ∀ x ∈ B, ∀ a : ℝ, x + a • z ∈ B)
    (hg : ContinuousOn g B)
    (proj : ∀ p ∈ B, ∀ q ∈ B, ∀ n : ℤ, g p = g q + (n : ℝ) → F p = F q)
    (hc : IsCompact C) (hne : C.Nonempty) (hsub : C ⊆ B)
    (rep : ∀ p ∈ B, ∃ q ∈ C, g p - χ p = g q - χ q) :
    ∃ x ∈ B, segment ℝ x (x + z) ⊆ B ∧ F '' segment ℝ x (x + z) = F '' B ∧
      ‖(x + z) - x‖ ≤ ‖z‖ := by
  have hcont : ContinuousOn (fun p => g p - χ p) C :=
    (hg.mono hsub).sub χ.continuous.continuousOn
  obtain ⟨x, hx, hmin⟩ := hc.exists_isMinOn hne hcont
  have hseg : segment ℝ x (x + z) ⊆ B := by
    rintro _ ⟨a, b, _, _, hab, rfl⟩
    rw [show a • x + b • (x + z) = x + b • z by
      rw [smul_add, ← add_assoc, ← add_smul, hab, one_smul]]
    exact line x (hsub hx) b
  obtain ⟨q, hq, he⟩ := rep (x + z) (hseg (right_mem_segment ℝ x (x + z)))
  have hle : g x - χ x ≤ g q - χ q := hmin hq
  rw [map_add, hz] at he
  exact ⟨x, hsub hx, hseg, winding_cover hg proj hseg (by linarith), by simp⟩

end

/-- A lattice representative near the half-step on the winding axis gives
the factor two bound. No shortest-vector assumption is needed. -/
theorem winding_radius {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    {z d : E} {D : ℝ} {n : ℤ}
    (hproj : ⟪d, z⟫ = (n : ℝ) * ‖z‖ ^ 2)
    (hd : ‖d - (1 / 2 : ℝ) • z‖ ≤ D) : ‖z‖ ≤ 2 * D := by
  have hest := (abs_real_inner_le_norm (d - (1 / 2 : ℝ) • z) z).trans
    (mul_le_mul_of_nonneg_right hd (norm_nonneg z))
  rw [inner_sub_left, real_inner_smul_left, real_inner_self_eq_norm_sq, hproj] at hest
  have hhalf : ‖z‖ ^ 2 / 2 ≤ D * ‖z‖ := by
    rcases le_or_gt n 0 with hn | hn
    · have hn' : (n : ℝ) ≤ 0 := by exact_mod_cast hn
      linarith only [(abs_le.mp hest).1, mul_nonpos_of_nonpos_of_nonneg hn' (sq_nonneg ‖z‖)]
    · have hn' : (1 : ℝ) ≤ n := by exact_mod_cast (show (1 : ℤ) ≤ n by omega)
      linarith only [(abs_le.mp hest).2, mul_le_mul_of_nonneg_right hn' (sq_nonneg ‖z‖)]
  have hD : 0 ≤ D := (norm_nonneg _).trans hd
  rcases (norm_nonneg z).eq_or_lt with hz | hz
  · linarith only [hz, hD]
  · exact le_of_mul_le_mul_right (by linarith only [hhalf]) hz

/-- The image-preserving scan has length at most twice the radius whenever
a representative of the half-step satisfies the integral projection law. -/
theorem winding_twice_radius {E Y : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    {B C : Set E} {g : E → ℝ} {F : E → Y} {z : E} {D : ℝ}
    (χ : E →L[ℝ] ℝ) (hz : χ z = 1)
    (line : ∀ x ∈ B, ∀ a : ℝ, x + a • z ∈ B)
    (hg : ContinuousOn g B)
    (proj : ∀ p ∈ B, ∀ q ∈ B, ∀ n : ℤ, g p = g q + (n : ℝ) → F p = F q)
    (hc : IsCompact C) (hne : C.Nonempty) (hsub : C ⊆ B)
    (rep : ∀ p ∈ B, ∃ q ∈ C, g p - χ p = g q - χ q)
    (half : ∃ (d : E) (n : ℤ), ⟪d, z⟫ = (n : ℝ) * ‖z‖ ^ 2 ∧ ‖d - (1 / 2 : ℝ) • z‖ ≤ D) :
    ∃ x ∈ B, segment ℝ x (x + z) ⊆ B ∧ F '' segment ℝ x (x + z) = F '' B ∧
      ‖(x + z) - x‖ ≤ 2 * D := by
  obtain ⟨x, hx, hseg, hcover, hlen⟩ := winding_upper χ hz line hg proj hc hne hsub rep
  obtain ⟨d, n, hproj, hd⟩ := half
  exact ⟨x, hx, hseg, hcover, hlen.trans (winding_radius hproj hd)⟩

end PhaseScan

/-!
Compression of a continuous observation through a real line or a circle.
The normalizing coordinate is an input. The real lift is constructed here.
-/

namespace PhaseScan

open Set Metric

variable {E Y : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
variable {F : E → Y} {B C : Set E}

/-- A continuous coordinate on the normalized curve determines the observation.
Distinct normalized points can give the same observation. -/
def CurveCoordinate (F : E → Y) : Prop :=
  (∃ h : E → ℝ, Continuous h ∧ ∀ x y, h x = h y → F x = F y) ∨
  (∃ h : E → AddCircle (1 : ℝ), Continuous h ∧ ∀ x y, h x = h y → F x = F y)

/-- Lift a circle coordinate on the entire real parameter space. -/
theorem circle_lift {h : E → AddCircle (1 : ℝ)} (hc : Continuous h) :
    ∃ g : E → ℝ, Continuous g ∧ ∀ x, (g x : AddCircle (1 : ℝ)) = h x := by
  let _ : LocallyPathConnectedSpace E :=
    LocallyPathConnectedSpace.of_bases (p := fun _ : E => fun r : ℝ => 0 < r)
      (s := Metric.ball) (fun _ => Metric.nhds_basis_ball)
      (fun x r hr => (convex_ball x r).isPathConnected ⟨x, mem_ball_self hr⟩)
  obtain ⟨a, _, ha⟩ := AddCircle.eq_coe_Ico (h 0)
  obtain ⟨G, ⟨_, hG⟩, _⟩ := (AddCircle.isCoveringMap_coe (1 : ℝ)).existsUnique_continuousMap_lifts
    (⟨h, hc⟩ : C(E, AddCircle (1 : ℝ))) (0 : E) a ha
  exact ⟨G, G.continuous, fun x => congrFun hG x⟩

/-- The increment of a lift under any period of the normalized map is
a single integer, even for an observation with self-intersections. -/
theorem period_increment {g : E → ℝ} (hg : Continuous g) (v : E)
    (per : ∀ x, (g (x + v) : AddCircle (1 : ℝ)) = (g x : AddCircle (1 : ℝ))) :
    ∃ n : ℤ, ∀ x, g (x + v) = g x + (n : ℝ) := by
  let f : E → ℝ := fun x => g (x + v) - g x
  have hf : Continuous f := (hg.comp (continuous_id.add continuous_const)).sub hg
  have h0 (x : E) : (f x : AddCircle (1 : ℝ)) = 0 := by
    unfold f
    rw [AddCircle.coe_sub, per, sub_self]
  have eq : f = fun _ => f 0 := by
    apply (AddCircle.isCoveringMap_coe (1 : ℝ)).eq_of_comp_eq hf continuous_const _ 0 rfl
    funext x
    exact (h0 x).trans (h0 0).symm
  obtain ⟨n, hn⟩ := (AddCircle.coe_eq_zero_iff (1 : ℝ)).mp (h0 0)
  have hcast : (n : ℝ) = f 0 := by simpa using hn
  refine ⟨n, fun x => ?_⟩
  have hx : g (x + v) - g x = (n : ℝ) := (congrFun eq x).trans hcast.symm
  linarith

theorem lift_coordinate (hF : CurveCoordinate F) :
    ∃ g : E → ℝ, Continuous g ∧ ∀ x y, g x = g y → F x = F y := by
  rcases hF with h | ⟨h, hc, hproj⟩
  · exact h
  obtain ⟨g, hg, hp⟩ := circle_lift hc
  refine ⟨g, hg, fun x y he => hproj x y ?_⟩
  rw [← hp x, ← hp y, he]

/-- A segment spanning the extrema of a continuous real coordinate covers
the image. The endpoints may be chosen anywhere in the two extreme fibers. -/
theorem segment_of_extrema {g : E → ℝ} (hB : Convex ℝ B) (hg : ContinuousOn g B)
    (proj : ∀ p ∈ B, ∀ q ∈ B, g p = g q → F p = F q)
    {x y : E} (hx : x ∈ B) (hy : y ∈ B)
    (hlo : ∀ p ∈ B, g x ≤ g p) (hhi : ∀ p ∈ B, g p ≤ g y) :
    segment ℝ x y ⊆ B ∧ F '' segment ℝ x y = F '' B := by
  have hs := hB.segment_subset hx hy
  refine ⟨hs, Subset.antisymm (image_mono hs) ?_⟩
  rintro _ ⟨p, hp, rfl⟩
  obtain ⟨q, hq, he⟩ := (convex_segment x y).isPreconnected.intermediate_value
    (left_mem_segment ℝ x y) (right_mem_segment ℝ x y) (hg.mono hs)
    (show g p ∈ Icc (g x) (g y) from ⟨hlo p hp, hhi p hp⟩)
  exact ⟨q, hq, proj q (hs hq) p hp he⟩

theorem compact_compression (hF : CurveCoordinate F)
    (hB : Convex ℝ B) (hc : IsCompact B) (hne : B.Nonempty) :
    ∃ x ∈ B, ∃ y ∈ B, segment ℝ x y ⊆ B ∧ F '' segment ℝ x y = F '' B := by
  obtain ⟨g, hg, hp⟩ := lift_coordinate hF
  obtain ⟨x, hx, hlo⟩ := hc.exists_isMinOn hne hg.continuousOn
  obtain ⟨y, hy, hhi⟩ := hc.exists_isMaxOn hne hg.continuousOn
  exact ⟨x, hx, y, hy, segment_of_extrema hB hg.continuousOn
    (fun p _ q _ => hp p q) hx hy (fun _ ha => hlo ha) (fun _ ha => hhi ha)⟩

/-- A ball giving one representative per observation suffices. In particular
the radius may be the quotient circumradius. No winding criterion is needed. -/
theorem radius_compression [ProperSpace E] (hF : CurveCoordinate F)
    (hB : Convex ℝ B) (closed : IsClosed B) (hne : B.Nonempty)
    (o : E) (R : ℝ)
    (rep : ∀ x ∈ B, ∃ y ∈ B, dist y o ≤ R ∧ F y = F x) :
    ∃ x ∈ B, ∃ y ∈ B, segment ℝ x y ⊆ B ∧ F '' segment ℝ x y = F '' B ∧
      ‖y - x‖ ≤ 2 * R := by
  let A := closedBall o R ∩ B
  have hc : IsCompact A := (isCompact_closedBall o R).inter_right closed
  have hA : Convex ℝ A := (convex_closedBall o R).inter hB
  obtain ⟨a, ha⟩ := hne
  obtain ⟨b, hb, hd, _⟩ := rep a ha
  have hneA : A.Nonempty := ⟨b, hd, hb⟩
  obtain ⟨x,hx,y,hy,hs,he⟩ := compact_compression hF hA hc hneA
  refine ⟨x, hx.2, y, hy.2, fun p hp => (hs hp).2, he.trans ?_, ?_⟩
  · refine Subset.antisymm (image_mono inter_subset_right) ?_
    rintro _ ⟨p, hp, rfl⟩
    obtain ⟨q, hq, hdist, heq⟩ := rep p hp
    exact ⟨q, ⟨hdist, hq⟩, heq⟩
  · rw [← dist_eq_norm, two_mul]
    exact (dist_triangle_right y x o).trans (add_le_add hy.1 hx.1)

/-- When the real coordinate descends, the quotient diameter D suffices. -/
theorem diameter_compression {g : E → ℝ} {D : ℝ}
    (hB : Convex ℝ B) (hg : ContinuousOn g B)
    (proj : ∀ p ∈ B, ∀ q ∈ B, g p = g q → F p = F q)
    (hc : IsCompact C) (hne : C.Nonempty) (hsub : C ⊆ B)
    (rep : ∀ p ∈ B, ∃ q ∈ C, g p = g q)
    (near : ∀ x ∈ B, ∀ y ∈ B, ∃ v ∈ B, g v = g y ∧ ‖v - x‖ ≤ D) :
    ∃ x ∈ B, ∃ y ∈ B, segment ℝ x y ⊆ B ∧ F '' segment ℝ x y = F '' B ∧
      ‖y - x‖ ≤ D := by
  obtain ⟨x,hx,hlo⟩ := hc.exists_isMinOn hne (hg.mono hsub)
  obtain ⟨y,hy,hhi⟩ := hc.exists_isMaxOn hne (hg.mono hsub)
  obtain ⟨v,hv,hvy,hvD⟩ := near x (hsub hx) y (hsub hy)
  refine ⟨x,hsub hx,v,hv,?_,?_,hvD⟩
  · exact hB.segment_subset (hsub hx) hv
  · refine (segment_of_extrema hB hg proj (hsub hx) hv ?_ ?_).2
    · intro p hp
      obtain ⟨q,hq,he⟩ := rep p hp
      rw [he]
      exact hlo hq
    · intro p hp
      obtain ⟨q,hq,he⟩ := rep p hp
      rw [he,hvy]
      exact hhi hq

end PhaseScan

namespace PhaseScan

open Filter Topology

variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
variable {Z : E → ℂ} {T : E → ℝ} {p : E}

/-- Regard a complex observation as a pair of real observations. -/
theorem complex_plane_analytic {S : Set E} (hZ : AnalyticOnNhd ℝ Z S) :
    AnalyticOnNhd ℝ (fun x => ((Z x).re, (Z x).im)) S := by
  intro p hp
  exact ((Complex.reCLM.prod Complex.imCLM).analyticAt _).comp (hZ p hp)

/-- Both determinants for an angular coordinate are multiples of the
original planar determinant. No division by a coordinate is needed. -/
theorem angular_minors_algebra (a b z : ℂ)
    (h : a.re * b.im - a.im * b.re = 0) :
    (a / z).im * b.re - a.re * (b / z).im = 0 ∧
    (a / z).im * b.im - a.im * (b / z).im = 0 := by
  rw [Complex.div_im, Complex.div_im]
  constructor
  · calc
      _ = -(z.re / Complex.normSq z) * (a.re * b.im - a.im * b.re) := by ring
      _ = 0 := by rw [h, mul_zero]
  · calc
      _ = -(z.im / Complex.normSq z) * (a.re * b.im - a.im * b.re) := by ring
      _ = 0 := by rw [h, mul_zero]

/-- If T has the logarithmic angular differential, a vanishing planar
minor forces the scalar graph minors for T and each coordinate to vanish.
Nonvanishing of Z is needed to derive the differential, not for this implication. -/
theorem angular_minors (hZ : AnalyticAt ℝ Z p)
    (hT : ∀ v, fderiv ℝ T p v = (fderiv ℝ Z p v / Z p).im)
    (hrank : ∀ u v : E,
      (fderiv ℝ (fun x => ((Z x).re, (Z x).im)) p u).1 *
      (fderiv ℝ (fun x => ((Z x).re, (Z x).im)) p v).2 -
      (fderiv ℝ (fun x => ((Z x).re, (Z x).im)) p u).2 *
      (fderiv ℝ (fun x => ((Z x).re, (Z x).im)) p v).1 = 0) :
    (∀ u v : E, fderiv ℝ T p u * fderiv ℝ (fun x => (Z x).re) p v -
      fderiv ℝ (fun x => (Z x).re) p u * fderiv ℝ T p v = 0) ∧
    (∀ u v : E, fderiv ℝ T p u * fderiv ℝ (fun x => (Z x).im) p v -
      fderiv ℝ (fun x => (Z x).im) p u * fderiv ℝ T p v = 0) := by
  have dz := hZ.differentiableAt.hasFDerivAt
  have df : HasFDerivAt (fun x => ((Z x).re, (Z x).im))
      ((Complex.reCLM.prod Complex.imCLM).comp (fderiv ℝ Z p)) p :=
    (Complex.reCLM.prod Complex.imCLM).hasFDerivAt.comp p dz
  rw [df.fderiv] at hrank
  have h (u v : E) := angular_minors_algebra (fderiv ℝ Z p u) (fderiv ℝ Z p v) (Z p)
    (hrank u v)
  constructor
  · intro u v
    rw [hT, hT, df.fst.fderiv]
    exact (h u v).1
  · intro u v
    rw [hT, hT, df.snd.fderiv]
    exact (h u v).2


end PhaseScan

namespace PhaseScan

open Filter Set Topology

variable {E : Type*} [NormedAddCommGroup E]

/-- A continuous choice of logarithm is locally a translate of the
principal logarithm of a quotient close to one. -/
private theorem local_logarithm {Z L : E → ℂ} (hL : Continuous L)
    (he : ∀ p, Complex.exp (L p) = Z p) (p : E) :
    L =ᶠ[𝓝 p] fun y => Complex.log (Z y / Z p) + L p := by
  have hc : Continuous (fun y => (L y - L p).im) :=
    Complex.continuous_im.comp (hL.sub continuous_const)
  have hi : (L p - L p).im ∈ Ioo (-Real.pi) Real.pi := by
    simp [Real.pi_pos]
  have hn : ∀ᶠ y in 𝓝 p, (L y - L p).im ∈ Ioo (-Real.pi) Real.pi :=
    hc.continuousAt.preimage_mem_nhds (isOpen_Ioo.mem_nhds hi)
  filter_upwards [hn] with y hy
  rw [← he y, ← he p, ← Complex.exp_sub, Complex.log_exp hy.1 hy.2.le, sub_add_cancel]

variable [NormedSpace ℝ E]

/-- Every nowhere-zero real analytic complex function on a real
normed space admits a real analytic logarithm, with its differential. -/
theorem analytic_logarithm {Z : E → ℂ} (hZ : AnalyticOnNhd ℝ Z univ)
    (hne : ∀ p, Z p ≠ 0) :
    ∃ L : E → ℂ, Continuous L ∧ AnalyticOnNhd ℝ L univ ∧
      (∀ p, Complex.exp (L p) = Z p) ∧
      ∀ p v, fderiv ℝ L p v = fderiv ℝ Z p v / Z p := by
  have hc : Continuous Z := continuous_iff_continuousAt.mpr
    (fun p => (hZ p (mem_univ p)).continuousAt)
  obtain ⟨L, ⟨_, heq⟩, _⟩ := Complex.isCoveringMapOn_exp.existsUnique_continuousMap_lifts
    (⟨Z, hc⟩ : C(E, ℂ)) (a₀ := 0) (e₀ := Complex.log (Z 0))
    (Complex.exp_log (hne 0)) (fun p => hne p)
  have he : ∀ p, Complex.exp (L p) = Z p := fun p => congrFun heq p
  have ha : AnalyticOnNhd ℝ (⇑L) univ := by
    intro p hp
    have hr : Z p / Z p ∈ Complex.slitPlane := by
      rw [div_self (hne p)]
      exact Complex.one_mem_slitPlane
    have hlog : AnalyticAt ℝ Complex.log (Z p / Z p) :=
      (analyticAt_clog hr).restrictScalars
    have hq : AnalyticAt ℝ (fun y => Z y / Z p) p := (hZ p hp).div_const
    have ha' : AnalyticAt ℝ (fun y => Complex.log (Z y / Z p) + L p) p :=
      (hlog.comp (f := fun y => Z y / Z p) hq).add analyticAt_const
    exact ha'.congr (local_logarithm L.continuous he p).symm
  refine ⟨L, L.continuous, ha, he, ?_⟩
  intro p v
  have hd := (ha p (mem_univ p)).differentiableAt.hasFDerivAt.cexp
  have hz : HasFDerivAt Z (Z p • fderiv ℝ (⇑L) p) p := by
    rw [← he p]
    exact hd.congr_of_eventuallyEq (Eventually.of_forall (fun y => (he y).symm))
  rw [hz.fderiv]
  change fderiv ℝ (⇑L) p v = Z p * fderiv ℝ (⇑L) p v / Z p
  exact (mul_div_cancel_left₀ _ (hne p)).symm

/-- A single real analytic angle on the entire domain, in radians.
The formula for its derivative uses the original complex function. -/
theorem analytic_angle {Z : E → ℂ} (hZ : AnalyticOnNhd ℝ Z univ)
    (hne : ∀ p, Z p ≠ 0) :
    ∃ T : E → ℝ, Continuous T ∧ AnalyticOnNhd ℝ T univ ∧
      (∀ p, Complex.exp (Complex.I * (T p : ℂ)) = Z p / (‖Z p‖ : ℂ)) ∧
      ∀ p v, fderiv ℝ T p v = (fderiv ℝ Z p v / Z p).im := by
  obtain ⟨L, hc, ha, he, hd⟩ := analytic_logarithm hZ hne
  refine ⟨Complex.imCLM ∘ L, Complex.continuous_im.comp hc,
    fun p hp => (Complex.imCLM.analyticAt _).comp (ha p hp), ?_, ?_⟩
  · intro p
    have hir (z : ℂ) : Complex.I * (z.im : ℂ) = z - (z.re : ℂ) := by
      rw [eq_sub_iff_add_eq, add_comm, mul_comm]
      exact Complex.re_add_im z
    rw [Function.comp_apply, Complex.imCLM_apply, hir, Complex.exp_sub,
        ← he p, Complex.norm_exp, Complex.ofReal_exp]
  · intro p v
    have dh := Complex.imCLM.hasFDerivAt.comp p (ha p (mem_univ p)).differentiableAt.hasFDerivAt
    rw [dh.fderiv, ContinuousLinearMap.comp_apply, hd, Complex.imCLM_apply]

end PhaseScan

namespace PhaseScan

open Filter Set Topology

variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]

/-- Lift the continuous extension through the projection. Only on the
open set where the projection is the identity do we differentiate. -/
theorem restricted_logarithm {B S : Set E} {Z : E → ℂ}
    (hZ : AnalyticOnNhd ℝ Z univ) (hn : ∀ x ∈ B, Z x ≠ 0)
    (ho : IsOpen S) (hs : S ⊆ B) (proj : E → E) (hc : Continuous proj)
    (hmem : ∀ x, proj x ∈ B) (hid : ∀ x ∈ S, proj x = x) :
    ∃ L : E → ℂ, Continuous L ∧ (∀ p ∈ S, AnalyticAt ℝ L p) ∧
      (∀ p, Complex.exp (L p) = Z (proj p)) ∧
      ∀ p ∈ S, ∀ v, fderiv ℝ L p v = fderiv ℝ Z p v / Z p := by
  let W := Z ∘ proj
  have hzc : Continuous Z := continuous_iff_continuousAt.mpr
    (fun p => (hZ p (mem_univ p)).continuousAt)
  have hW : Continuous W := hzc.comp hc
  have hw : ∀ p, W p ≠ 0 := fun p => hn _ (hmem p)
  obtain ⟨L, ⟨_, heq⟩, _⟩ := Complex.isCoveringMapOn_exp.existsUnique_continuousMap_lifts
    (⟨W, hW⟩ : C(E, ℂ)) (a₀ := 0) (e₀ := Complex.log (W 0))
    (Complex.exp_log (hw 0)) hw
  have he : ∀ p, Complex.exp (L p) = W p := fun p => congrFun heq p
  have heS (p : E) (hp : p ∈ S) : Complex.exp (L p) = Z p := by
    rw [he, show W p = Z (proj p) from rfl, hid p hp]
  have ha : ∀ p ∈ S, AnalyticAt ℝ (⇑L) p := by
    intro p hp
    have hr : Z p / Z p ∈ Complex.slitPlane := by
      rw [div_self (hn p (hs hp))]
      exact Complex.one_mem_slitPlane
    have hlog : AnalyticAt ℝ Complex.log (Z p / Z p) :=
      (analyticAt_clog hr).restrictScalars
    have hq : AnalyticAt ℝ (fun y => Z y / Z p) p := (hZ p (mem_univ p)).div_const
    have ha' : AnalyticAt ℝ (fun y => Complex.log (Z y / Z p) + L p) p :=
      (hlog.comp (f := fun y => Z y / Z p) hq).add analyticAt_const
    apply ha'.congr
    filter_upwards [local_logarithm L.continuous he p, ho.mem_nhds hp] with y hy hys
    simpa only [W, Function.comp_apply, hid p hp, hid y hys] using hy.symm
  refine ⟨L, L.continuous, ha, he, ?_⟩
  intro p hp v
  have hd := (ha p hp).differentiableAt.hasFDerivAt.cexp
  have hz : HasFDerivAt Z (Z p • fderiv ℝ (⇑L) p) p := by
    rw [← heS p hp]
    apply hd.congr_of_eventuallyEq
    filter_upwards [ho.mem_nhds hp] with y hy
    exact (heS y hy).symm
  rw [hz.fderiv]
  change fderiv ℝ (⇑L) p v = Z p * fderiv ℝ (⇑L) p v / Z p
  exact (mul_div_cancel_left₀ _ (hn p (hs hp))).symm

/-- Z may vanish outside the permitted phase set B. -/
theorem restricted_angle {B S : Set E} {Z : E → ℂ}
    (hZ : AnalyticOnNhd ℝ Z univ) (hn : ∀ x ∈ B, Z x ≠ 0)
    (ho : IsOpen S) (hs : S ⊆ B) (proj : E → E) (hc : Continuous proj)
    (hmem : ∀ x, proj x ∈ B) (hid : ∀ x ∈ S, proj x = x) :
    ∃ T : E → ℝ, Continuous T ∧ (∀ p ∈ S, AnalyticAt ℝ T p) ∧
      ∀ p ∈ S, ∀ v, fderiv ℝ T p v = (fderiv ℝ Z p v / Z p).im := by
  obtain ⟨L, hL, ha, _, hd⟩ := restricted_logarithm hZ hn ho hs proj hc hmem hid
  refine ⟨Complex.imCLM ∘ L, Complex.continuous_im.comp hL,
    fun p hp => (Complex.imCLM.analyticAt _).comp (ha p hp), ?_⟩
  intro p hp v
  have dh := Complex.imCLM.hasFDerivAt.comp p (ha p hp).differentiableAt.hasFDerivAt
  rw [dh.fderiv, ContinuousLinearMap.comp_apply, hd p hp, Complex.imCLM_apply]

end PhaseScan

namespace PhaseScan

open scoped RealInnerProductSpace
open Filter Set Topology

/-- Nearest-point projection onto a compact convex set is nonexpansive and
fixes that set. The ambient inner product space need not be complete. -/
theorem convex_retraction {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    {B : Set E} (hc : IsCompact B) (hv : Convex ℝ B) (hne : B.Nonempty) :
    ∃ p : E → E, Continuous p ∧ (∀ x, p x ∈ B) ∧ ∀ x ∈ B, p x = x := by
  choose p hp hm using exists_norm_eq_iInf_of_complete_convex hne hc.isComplete hv
  have hproj (x : E) := (norm_eq_iInf_iff_real_inner_le_zero hv (hp x)).mp (hm x)
  have hlip : LipschitzWith 1 p := by
    apply LipschitzWith.of_dist_le_mul
    intro x y
    rw [dist_eq_norm, dist_eq_norm, NNReal.coe_one, one_mul]
    have h₁ := hproj x _ (hp y)
    have h₂ := hproj y _ (hp x)
    have h₃ : ⟪p x - p y, p x - p y⟫ ≤ ⟪x - y, p x - p y⟫ := by
      rw [← neg_sub (p x) (p y), inner_neg_right] at h₁
      rw [inner_sub_left] at h₁ h₂
      rw [inner_sub_left, inner_sub_left]
      linarith only [h₁, h₂]
    have h₄ := h₃.trans ((le_abs_self _).trans (abs_real_inner_le_norm _ _))
    rw [real_inner_self_eq_norm_sq, sq] at h₄
    rcases (norm_nonneg (p x - p y)).eq_or_lt with he | he
    · exact he.symm.trans_le (norm_nonneg _)
    exact le_of_mul_le_mul_right h₄ he
  refine ⟨p, hlip.continuous, hp, ?_⟩
  intro x hx
  have h := hproj x x hx
  rw [real_inner_self_eq_norm_sq] at h
  exact (sub_eq_zero.mp (norm_eq_zero.mp (by nlinarith : ‖x - p x‖ = 0))).symm

/-- For sets with interior, radial contraction in the Minkowski gauge
gives a continuous retraction in any real normed space. -/
theorem convex_retraction_interior {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    {B : Set E} (hc : IsClosed B) (hv : Convex ℝ B) (hi : (interior B).Nonempty) :
    ∃ p : E → E, Continuous p ∧ (∀ x, p x ∈ B) ∧ ∀ x ∈ B, p x = x := by
  obtain ⟨a, ha⟩ := hi
  let K := (fun x : E => a + x) ⁻¹' B
  have hshift : Continuous (fun x : E => a + x) := continuous_const.add continuous_id
  have hk : IsClosed K := hc.preimage hshift
  have h0 : K ∈ 𝓝 (0 : E) := by
    apply hshift.continuousAt.preimage_mem_nhds
    simpa using mem_interior_iff_mem_nhds.mp ha
  have hkv : Convex ℝ K := by
    intro x hx y hy c d hc' hd he
    change a + (c • x + d • y) ∈ B
    rw [show a + (c • x + d • y) = c • (a + x) + d • (a + y) by
      rw [smul_add, smul_add, add_add_add_comm, ← add_smul, he, one_smul]]
    exact hv hx hy hc' hd he
  let r := fun x => max (1 : ℝ) (gauge K (x - a))
  have hr : Continuous r :=
    continuous_const.max ((continuous_gauge hkv h0).comp (continuous_id.sub continuous_const))
  have hpos (x : E) : 0 < r x := lt_of_lt_of_le zero_lt_one (le_max_left _ _)
  refine ⟨fun x => a + (r x)⁻¹ • (x - a),
    continuous_const.add ((hr.inv₀ fun x => (hpos x).ne').smul
      (continuous_id.sub continuous_const)), ?_, ?_⟩
  · intro x
    change (r x)⁻¹ • (x - a) ∈ K
    have hm := gauge_le_one_iff_mem_closure (x := (r x)⁻¹ • (x - a)) hkv h0
    rw [hk.closure_eq] at hm
    apply hm.mp
    rw [gauge_smul_of_nonneg (inv_nonneg.mpr (hpos x).le), smul_eq_mul,
      inv_mul_le_iff₀ (hpos x), mul_one]
    exact le_max_right _ _
  · intro x hx
    have hx' : x - a ∈ K := by
      change a + (x - a) ∈ B
      simpa using hx
    have he : r x = 1 := max_eq_left (gauge_le_one_of_mem hx')
    simp [he]


end PhaseScan

namespace PhaseScan

open Set Filter Topology

variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] [CompleteSpace E]
variable {B S : Set E} {F : E → ℝ × ℝ}


omit [NormedSpace ℝ E] [CompleteSpace E] in
/-- On an open connected region, compatible local graphs determine
the value at the same level anywhere in its closure. -/
theorem scalar_closure {X Y : E → ℝ} (hc : Continuous X) (hyc : Continuous Y)
    (hs : IsPreconnected S) (ho : IsOpen S)
    (op : ∀ p ∈ S, map X (𝓝 p) = 𝓝 (X p))
    (charts : ∀ p ∈ S, ∃ f : ℝ → ℝ, AnalyticAt ℝ f (X p) ∧ ∀ᶠ z in 𝓝 p, Y z = f (X z))
    {x y : E} (hx : x ∈ S) (hy : y ∈ closure S) (he : X x = X y) : Y x = Y y := by
  obtain ⟨f,hf,heq⟩ := charts x hx
  have htend : Tendsto X (𝓝[S] y) (𝓝 (X x)) := by
    rw [he]
    exact hc.continuousAt.continuousWithinAt
  have hl : ∀ᶠ t in 𝓝 (X x), ∃ p ∈ S, X p = t ∧ Y p = f t := by
    rw [← op x hx]
    apply eventually_map.mpr
    filter_upwards [ho.eventually_mem hx, heq] with p hp hfp
    exact ⟨p,hp,rfl,hfp⟩
  have ha : Y =ᶠ[𝓝[S] y] f ∘ X := by
    filter_upwards [self_mem_nhdsWithin, htend.eventually hl] with p hp h
    obtain ⟨q,hq,hqp,hf'⟩ := h
    exact (global_graph hs (fun _ _ => hc.continuousAt) op charts hp hq hqp.symm).trans hf'
  have : (𝓝[S] y).NeBot := mem_closure_iff_nhdsWithin_neBot.mp hy
  have h1 : Tendsto Y (𝓝[S] y) (𝓝 (Y y)) := hyc.continuousAt.continuousWithinAt
  have h2 : Tendsto (f ∘ X) (𝓝[S] y) (𝓝 (f (X x))) := hf.continuousAt.tendsto.comp htend
  exact heq.self_of_nhds.trans (tendsto_nhds_unique h2 (h1.congr' ha))

/-- A real observable with a regular differential on the dense set
and locally compatible tangents gives a straight covering segment. -/
theorem coordinate_compression {T : E → ℝ} (hF : AnalyticOnNhd ℝ F univ)
    (hT : Continuous T) (aT : ∀ p ∈ S, AnalyticAt ℝ T p)
    (hc : IsCompact B) (hcB : Convex ℝ B) (hn : B.Nonempty)
    (hs : IsPreconnected S) (ho : IsOpen S) (hsub : S ⊆ B) (hd : B ⊆ closure S)
    (reg : ∀ p ∈ S, ∃ v, fderiv ℝ T p v ≠ 0)
    (minors : ∀ p ∈ S, ∀ u w,
      (fderiv ℝ T p u * (fderiv ℝ F p w).1 - (fderiv ℝ F p u).1 * fderiv ℝ T p w = 0) ∧
      (fderiv ℝ T p u * (fderiv ℝ F p w).2 - (fderiv ℝ F p u).2 * fderiv ℝ T p w = 0)) :
    ∃ x ∈ B, ∃ y ∈ B, segment ℝ x y ⊆ B ∧ F '' segment ℝ x y = F '' B := by
  have hcont : Continuous F := continuous_iff_continuousAt.mpr fun a => (hF a (mem_univ _)).continuousAt
  have op : ∀ p ∈ S, map T (𝓝 p) = 𝓝 (T p) := by
    intro p hp
    obtain ⟨v,hv⟩ := reg p hp
    apply (aT p hp).hasStrictFDerivAt.map_nhds_eq_of_surj
    apply LinearMap.range_eq_top.mpr
    intro t
    refine ⟨(t / fderiv ℝ T p v) • v, ?_⟩
    change fderiv ℝ T p ((t / fderiv ℝ T p v) • v) = t
    rw [map_smul, smul_eq_mul, div_mul_cancel₀ _ hv]
  have key : ∀ p ∈ S, ∀ q ∈ closure S, T p = T q → F p = F q := by
    intro p hp q hq he
    apply Prod.ext
    · apply scalar_closure hT hcont.fst hs ho op _ hp hq he
      intro a ha
      obtain ⟨v,hv⟩ := reg a ha
      apply local_analytic_graph (v := v) (aT a ha)
        (((ContinuousLinearMap.fst ℝ ℝ ℝ).analyticAt _).comp (hF a (mem_univ a))) hv
      filter_upwards [ho.eventually_mem ha] with z hz
      intro u w
      change fderiv ℝ T z u * fderiv ℝ (fun p => (F p).1) z w -
        fderiv ℝ (fun p => (F p).1) z u * fderiv ℝ T z w = 0
      rw [(hF z (mem_univ z)).differentiableAt.hasFDerivAt.fst.fderiv]
      exact (minors z hz u w).1
    · apply scalar_closure hT hcont.snd hs ho op _ hp hq he
      intro a ha
      obtain ⟨v,hv⟩ := reg a ha
      apply local_analytic_graph (v := v) (aT a ha)
        (((ContinuousLinearMap.snd ℝ ℝ ℝ).analyticAt _).comp (hF a (mem_univ a))) hv
      filter_upwards [ho.eventually_mem ha] with z hz
      intro u w
      change fderiv ℝ T z u * fderiv ℝ (fun p => (F p).2) z w -
        fderiv ℝ (fun p => (F p).2) z u * fderiv ℝ T z w = 0
      rw [(hF z (mem_univ z)).differentiableAt.hasFDerivAt.snd.fderiv]
      exact (minors z hz u w).2
  obtain ⟨x,hx,hlo⟩ := hc.exists_isMinOn hn hT.continuousOn
  obtain ⟨y,hy,hhi⟩ := hc.exists_isMaxOn hn hT.continuousOn
  have hseg := hcB.segment_subset hx hy
  refine ⟨x,hx,y,hy,hseg,Subset.antisymm (image_mono hseg) ?_⟩
  have incl : F '' S ⊆ F '' segment ℝ x y := by
    rintro _ ⟨p,hp,rfl⟩
    obtain ⟨q,hq,he⟩ := (convex_segment x y).isPreconnected.intermediate_value
      (left_mem_segment ℝ x y) (right_mem_segment ℝ x y) hT.continuousOn
      (show T p ∈ Icc (T x) (T y) from ⟨hlo (hsub hp),hhi (hsub hp)⟩)
    exact ⟨q,hq,(key p hp q (hd (hseg hq)) he.symm).symm⟩
  have hcompact : IsCompact (segment ℝ x y) := by
    rw [segment_eq_image]
    exact isCompact_Icc.image (by fun_prop)
  exact (image_mono hd).trans ((image_closure_subset_closure_image hcont).trans
    (closure_minimal incl (hcompact.image hcont).isClosed))

/-- End-to-end compression from thin analytic data. Only a dense open
connected set needs a nonstationary first coordinate. Neither an analytic
normalization nor a phase lift is supplied to this theorem. -/
theorem regular_compression (hF : AnalyticOnNhd ℝ F univ)
    (hi : (interior B).Nonempty) (ht : interior (F '' B) = ∅)
    (hc : IsCompact B) (hcB : Convex ℝ B)
    (hs : IsPreconnected S) (ho : IsOpen S) (hsub : S ⊆ B) (hd : B ⊆ closure S)
    (reg : ∀ p ∈ S, ∃ v, (fderiv ℝ F p v).1 ≠ 0) :
    ∃ x ∈ B, ∃ y ∈ B, segment ℝ x y ⊆ B ∧ F '' segment ℝ x y = F '' B := by
  have hcont : Continuous F := continuous_iff_continuousAt.mpr fun a => (hF a (mem_univ _)).continuousAt
  refine coordinate_compression (T := fun p => (F p).1) hF hcont.fst
    (fun p _ => ((ContinuousLinearMap.fst ℝ ℝ ℝ).analyticAt _).comp (hF p (mem_univ p)))
    hc hcB (hi.mono interior_subset) hs ho hsub hd ?_ ?_
  · intro p hp
    obtain ⟨v,hv⟩ := reg p hp
    rw [(hF p (mem_univ p)).differentiableAt.hasFDerivAt.fst.fderiv]
    exact ⟨v,hv⟩
  · intro p _ u w
    rw [(hF p (mem_univ p)).differentiableAt.hasFDerivAt.fst.fderiv]
    constructor
    · exact sub_self _
    · exact planeMinor_zero hF isPreconnected_univ (subset_univ B) hi ht u w (mem_univ p)

/-- Explicit interface for the remaining singular factorization step.
This implication is a hypothesis, never registered as an axiom. -/
theorem compression_from_normalization (hF : AnalyticOnNhd ℝ F univ)
    (hi : (interior B).Nonempty) (ht : interior (F '' B) = ∅)
    (hc : IsCompact B) (hcB : Convex ℝ B)
    (normalize : (∀ x, Module.finrank ℝ (LinearMap.range (fderiv ℝ F x).toLinearMap) ≤ 1) →
      CurveCoordinate F) :
    ∃ x ∈ B, ∃ y ∈ B, segment ℝ x y ⊆ B ∧ F '' segment ℝ x y = F '' B := by
  exact compact_compression (normalize fun x => derivative_rank_le_one hF isPreconnected_univ
    (subset_univ B) hi ht (mem_univ x)) hcB hc (hi.mono interior_subset)

end PhaseScan


namespace PhaseScan

open Set

/-- Compression for loops with a regular angular observable. The input Z
is the spot relative to a fixed center. No chosen angular branch, real
phase lift or connectedness of individual level sets is assumed. -/
theorem angular_via_retraction {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    [CompleteSpace E] {B S : Set E} {Z : E → ℂ}
    (hZ : AnalyticOnNhd ℝ Z univ) (hne : ∀ p ∈ B, Z p ≠ 0)
    (proj : E → E) (cp : Continuous proj) (hp : ∀ x, proj x ∈ B) (hpS : ∀ x ∈ S, proj x = x)
    (hi : (interior B).Nonempty)
    (ht : interior ((fun x => ((Z x).re, (Z x).im)) '' B) = ∅)
    (hc : IsCompact B) (hcB : Convex ℝ B)
    (hs : IsPreconnected S) (ho : IsOpen S) (hsub : S ⊆ B) (hd : B ⊆ closure S)
    (reg : ∀ p ∈ S, ∃ v, (fderiv ℝ Z p v / Z p).im ≠ 0) :
    ∃ x ∈ B, ∃ y ∈ B, segment ℝ x y ⊆ B ∧ Z '' segment ℝ x y = Z '' B := by
  obtain ⟨T,hT,ha,hder⟩ := restricted_angle hZ hne ho hsub proj cp hp hpS
  let F := fun x => ((Z x).re, (Z x).im)
  have hF : AnalyticOnNhd ℝ F univ := complex_plane_analytic hZ
  have hreg : ∀ p ∈ S, ∃ v, fderiv ℝ T p v ≠ 0 := by
    intro p hp
    obtain ⟨v,hv⟩ := reg p hp
    exact ⟨v, by rw [hder p hp]; exact hv⟩
  have hm : ∀ p ∈ S, ∀ u w,
      (fderiv ℝ T p u * (fderiv ℝ F p w).1 - (fderiv ℝ F p u).1 * fderiv ℝ T p w = 0) ∧
      (fderiv ℝ T p u * (fderiv ℝ F p w).2 - (fderiv ℝ F p u).2 * fderiv ℝ T p w = 0) := by
    intro p hSp u w
    have hp := angular_minors (hZ p (mem_univ p)) (hder p hSp)
      (fun a b => planeMinor_zero hF isPreconnected_univ (subset_univ B) hi ht a b (mem_univ p))
    have df := (hF p (mem_univ p)).differentiableAt.hasFDerivAt
    have h1 := hp.1 u w
    have h2 := hp.2 u w
    change fderiv ℝ T p u * fderiv ℝ (fun x => (F x).1) p w -
      fderiv ℝ (fun x => (F x).1) p u * fderiv ℝ T p w = 0 at h1
    change fderiv ℝ T p u * fderiv ℝ (fun x => (F x).2) p w -
      fderiv ℝ (fun x => (F x).2) p u * fderiv ℝ T p w = 0 at h2
    rw [df.fst.fderiv] at h1
    rw [df.snd.fderiv] at h2
    exact ⟨h1,h2⟩
  obtain ⟨x, hx, y, hy, hseg, he⟩ := coordinate_compression hF hT
    ha hc hcB (hi.mono interior_subset) hs ho hsub hd hreg hm
  refine ⟨x, hx, y, hy, hseg, Subset.antisymm (image_mono hseg) ?_⟩
  rintro _ ⟨p,hp,rfl⟩
  obtain ⟨q,hq,hqp⟩ := (show F p ∈ F '' segment ℝ x y by rw [he]; exact mem_image_of_mem _ hp)
  exact ⟨q, hq, Complex.ext (congrArg Prod.fst hqp) (congrArg Prod.snd hqp)⟩

/-- The selected center need only avoid the image of B. The input Z
is the spot relative to a fixed center. No chosen angular branch, real
phase lift or connectedness of individual level sets is assumed. -/
theorem angular_compression {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    [CompleteSpace E] {B S : Set E} {Z : E → ℂ}
    (hZ : AnalyticOnNhd ℝ Z univ) (hne : ∀ p ∈ B, Z p ≠ 0)
    (hi : (interior B).Nonempty)
    (ht : interior ((fun x => ((Z x).re, (Z x).im)) '' B) = ∅)
    (hc : IsCompact B) (hcB : Convex ℝ B)
    (hs : IsPreconnected S) (ho : IsOpen S) (hsub : S ⊆ B) (hd : B ⊆ closure S)
    (reg : ∀ p ∈ S, ∃ v, (fderiv ℝ Z p v / Z p).im ≠ 0) :
    ∃ x ∈ B, ∃ y ∈ B, segment ℝ x y ⊆ B ∧ Z '' segment ℝ x y = Z '' B := by
  obtain ⟨proj,cp,hm,hid⟩ := convex_retraction_interior hc.isClosed hcB hi
  exact angular_via_retraction hZ hne proj cp hm (fun x hx => hid x (hsub hx))
    hi ht hc hcB hs ho hsub hd reg

end PhaseScan

#print axioms PhaseScan.planeMinor_analytic
#print axioms PhaseScan.planeMinor_zero
#print axioms PhaseScan.derivative_not_surjective
#print axioms PhaseScan.derivative_rank_le_one
#print axioms PhaseScan.local_graph
#print axioms PhaseScan.local_analytic_graph
#print axioms PhaseScan.plane_local_graph
#print axioms PhaseScan.thin_image_local_graph
#print axioms PhaseScan.global_thin_analytic_graph
#print axioms PhaseScan.join_trans
#print axioms PhaseScan.global_graph
#print axioms PhaseScan.even_coeff_radius
#print axioms PhaseScan.even_part_factor
#print axioms PhaseScan.even_germ_factor
#print axioms PhaseScan.odd_root_near
#print axioms PhaseScan.power_germ_continue
#print axioms PhaseScan.even_branch_of_power
#print axioms PhaseScan.parity_crossing
#print axioms PhaseScan.winding_cover
#print axioms PhaseScan.winding_upper
#print axioms PhaseScan.winding_radius
#print axioms PhaseScan.winding_twice_radius
#print axioms PhaseScan.circle_lift
#print axioms PhaseScan.period_increment
#print axioms PhaseScan.lift_coordinate
#print axioms PhaseScan.segment_of_extrema
#print axioms PhaseScan.compact_compression
#print axioms PhaseScan.radius_compression
#print axioms PhaseScan.diameter_compression
#print axioms PhaseScan.complex_plane_analytic
#print axioms PhaseScan.angular_minors_algebra
#print axioms PhaseScan.angular_minors
#print axioms PhaseScan.analytic_logarithm
#print axioms PhaseScan.analytic_angle
#print axioms PhaseScan.restricted_logarithm
#print axioms PhaseScan.restricted_angle
#print axioms PhaseScan.convex_retraction
#print axioms PhaseScan.convex_retraction_interior
#print axioms PhaseScan.scalar_closure
#print axioms PhaseScan.coordinate_compression
#print axioms PhaseScan.regular_compression
#print axioms PhaseScan.compression_from_normalization
#print axioms PhaseScan.angular_via_retraction
#print axioms PhaseScan.angular_compression
