import Compression

/-!
A real-variable proof of straight-segment compression for thin analytic plane
images, including singularities. No normalization is supplied by the caller.
See SingularCompression.md and RealBranches.md for the mathematical argument.
The final results are singular_lift, singular_compression and
singular_radius_compression.
-/

namespace PhaseScan

open Filter Set Topology

/-- A positive analytic unit has a positive analytic kth root locally.
The real exponential formula stays positive even outside this neighborhood. -/
private theorem positive_root {f : ℝ → ℝ} {p : ℝ} {k : ℕ}
    (hf : AnalyticAt ℝ f p) (hp : 0 < f p) (hk : 0 < k) :
    ∃ r : ℝ → ℝ, AnalyticAt ℝ r p ∧ (∀ t, 0 < r t) ∧
      (∀ᶠ t in 𝓝 p, r t ^ k = f t) := by
  have he : AnalyticAt ℝ (fun t => Real.log (f t) / (k : ℝ)) p :=
    (hf.log hp).div_const
  refine ⟨fun t => Real.exp (Real.log (f t) / (k : ℝ)), he.rexp,
    fun _ => Real.exp_pos _, ?_⟩
  have hk' : (k : ℝ) ≠ 0 := by positivity
  filter_upwards [hf.continuousAt.preimage_mem_nhds (Ioi_mem_nhds hp)] with t ht
  change 0 < f t at ht
  have hmul : (k : ℝ) * (Real.log (f t) / (k : ℝ)) = Real.log (f t) := by field_simp
  rw [← Real.exp_nat_mul, hmul, Real.exp_log ht]

/-- A nonconstant analytic germ is a signed positive integral power
of an orientation-preserving analytic local coordinate. -/
theorem power_chart {x : ℝ → ℝ} {p : ℝ}
    (ha : AnalyticAt ℝ x p) (hne : ¬ ∀ᶠ t in 𝓝 p, x t = x p) :
    ∃ (k : ℕ) (a : ℝ) (u v : ℝ → ℝ),
      0 < k ∧ (a = 1 ∨ a = -1) ∧ AnalyticAt ℝ u p ∧ AnalyticAt ℝ v 0 ∧
      u p = 0 ∧ v 0 = p ∧
      (∀ᶠ t in 𝓝 p, v (u t) = t) ∧ (∀ᶠ s in 𝓝 (0 : ℝ), u (v s) = s) ∧
      (∀ᶠ t in 𝓝 p, x t = x p + a * u t ^ k) ∧
      (∀ᶠ t in 𝓝[>] p, 0 < u t) := by
  have hf : AnalyticAt ℝ (fun t => x t - x p) p := ha.sub analyticAt_const
  have hz : ¬ ∀ᶠ t in 𝓝 p, x t - x p = 0 := by simpa only [sub_eq_zero] using hne
  obtain ⟨k, g, hg, hgp, hfac⟩ := hf.exists_eventuallyEq_pow_smul_nonzero_iff.mpr hz
  have hk : 0 < k := by
    by_contra! h
    have h0 : k = 0 := by omega
    have he := hfac.self_of_nhds
    simp only [h0, pow_zero, one_smul, sub_self] at he
    exact hgp he.symm
  obtain ⟨a, ha', hpos⟩ : ∃ a : ℝ, (a = 1 ∨ a = -1) ∧ 0 < a * g p := by
    rcases lt_or_gt_of_ne hgp with h | h
    · exact ⟨-1, Or.inr rfl, by linarith⟩
    · exact ⟨1, Or.inl rfl, by linarith⟩
  have hag : AnalyticAt ℝ (fun t => a * g t) p := analyticAt_const.mul hg
  obtain ⟨r, hr, hrpos, hrpow⟩ := positive_root hag hpos hk
  let u := fun t => (t - p) * r t
  have hu : AnalyticAt ℝ u p := (analyticAt_id.sub analyticAt_const).mul hr
  have hup : u p = 0 := by simp [u]
  have hd : deriv u p ≠ 0 := by
    have hd' := ((hasDerivAt_id' p).sub_const p).mul hr.differentiableAt.hasDerivAt
    have he : deriv u p = r p := by
      change deriv ((fun t => t - p) * r) p = r p
      simpa using hd'.deriv
    rw [he]
    exact (hrpos p).ne'
  let v := HasStrictDerivAt.localInverse u (deriv u p) p hu.hasStrictDerivAt hd
  have hv : AnalyticAt ℝ v (u p) := hu.analyticAt_localInverse hd
  have hl : ∀ᶠ t in 𝓝 p, v (u t) = t := hu.hasStrictDerivAt.eventually_left_inverse hd
  have hr' : ∀ᶠ s in 𝓝 (u p), u (v s) = s := hu.hasStrictDerivAt.eventually_right_inverse hd
  have hv0 := hl.self_of_nhds
  rw [hup] at hv hv0 hr'
  refine ⟨k, a, u, v, hk, ha', hu, hv, hup, hv0, hl, hr', ?_, ?_⟩
  · filter_upwards [hfac, hrpow] with t htg htr
    change x t - x p = (t - p) ^ k * g t at htg
    unfold u
    rw [mul_pow, htr]
    rcases ha' with h | h <;> subst a <;> linarith
  · filter_upwards [self_mem_nhdsWithin] with t ht
    exact mul_pos (sub_pos.mpr ht) (hrpos t)

/-- Remove a common square from both coordinates whenever the power is
even and the second coordinate has even germ. The exponent drops strictly. -/
theorem reduced_arc {k : ℕ} (hk : 0 < k) {b : ℝ → ℝ} (hb : AnalyticAt ℝ b 0) :
    ∃ (q m : ℕ) (c : ℝ → ℝ), 0 < q ∧ 0 < m ∧ k = m * q ∧ AnalyticAt ℝ c 0 ∧
      (Even q → ¬ ∀ᶠ s in 𝓝 (0 : ℝ), c s = c (-s)) ∧
      (∀ᶠ s in 𝓝 (0 : ℝ), b s = c (s ^ m)) := by
  induction k using Nat.strong_induction_on generalizing b with
  | h k ih =>
    by_cases h : Even k ∧ ∀ᶠ s in 𝓝 (0 : ℝ), b s = b (-s)
    · obtain ⟨⟨j, hj⟩, hsym⟩ := h
      obtain ⟨B, hB, hfac⟩ := even_germ_factor hb hsym
      obtain ⟨q, m, c, hq, hm, he, hc, hirr, hrec⟩ := ih j (by omega) (by omega) hB
      refine ⟨q, 2 * m, c, hq, by positivity, ?_, hc, hirr, ?_⟩
      · rw [hj, he]
        ring
      · have ht : Tendsto (fun s : ℝ => s ^ 2) (𝓝 0) (𝓝 0) := by
          have hcont : Continuous (fun s : ℝ => s ^ 2) := by fun_prop
          simpa using (hcont.tendsto (0 : ℝ))
        filter_upwards [hfac, ht.eventually hrec] with t htB htc
        rw [htB, pow_mul]
        exact htc
    · exact ⟨k, 1, b, hk, by decide, (one_mul k).symm, hb,
        fun e hs => h ⟨e, hs⟩, Eventually.of_forall fun s => by rw [pow_one]⟩

end PhaseScan

namespace PhaseScan

/-- A point on the real branch in the chosen power chart. -/
def OnArc (b : ℝ → ℝ) (a : ℝ) (q : ℕ) (r X Y : ℝ) : Prop :=
  ∃ s : ℝ, |s| < r ∧ X = a * s ^ q ∧ Y = b s

end PhaseScan

namespace PhaseScan

open Filter Set Topology

variable {x y b : ℝ → ℝ} {a r p : ℝ} {q : ℕ}

private theorem analytic_transfer {f g : ℝ → ℝ} {z : ℝ}
    (hf : AnalyticAt ℝ f z) (hg : AnalyticAt ℝ g z)
    (h : ∃ᶠ t in 𝓝[≠] z, f t = g t) : ∀ᶠ t in 𝓝 z, f t = g t :=
  (hf.eventually_eq_or_eventually_ne hg).resolve_right h

private theorem pick_sign {l : Filter ℝ} {P : ℝ → ℝ → Prop}
    (h : ∃ᶠ t in l, P 1 t ∨ P (-1) t) :
    ∃ d : ℝ, (d = 1 ∨ d = -1) ∧ ∃ᶠ t in l, P d t := by
  rcases frequently_or_distrib.mp h with h | h
  · exact ⟨1, Or.inl rfl, h⟩
  · exact ⟨-1, Or.inr rfl, h⟩

private theorem arc_sign {l : Filter ℝ} {ρ : ℝ → ℝ}
    (ha : a = 1 ∨ a = -1) (hq : 0 < q)
    (hρ : ∀ᶠ t in l, 0 ≤ ρ t ∧ ρ t ^ q = |x t|)
    (h : ∃ᶠ t in l, OnArc b a q r (x t) (y t)) :
    ∃ d : ℝ, (d = 1 ∨ d = -1) ∧
      ∃ᶠ t in l, x t = a * (d * ρ t) ^ q ∧ y t = b (d * ρ t) := by
  apply pick_sign (P := fun d t => x t = a * (d * ρ t) ^ q ∧ y t = b (d * ρ t))
  apply (h.and_eventually hρ).mono
  rintro t ⟨⟨s, _, hxs, hys⟩, hrho, he⟩
  have hsa : |s| = |ρ t| := by
    rw [abs_of_nonneg hrho]
    apply (pow_left_inj₀ (abs_nonneg s) hrho hq.ne').mp
    rw [he, hxs, abs_mul, abs_pow, show |a| = 1 by rcases ha with rfl | rfl <;> simp,
      one_mul]
  rcases abs_eq_abs.mp hsa with hs | hs
  · left
    simpa only [one_mul, ← hs] using And.intro hxs hys
  · right
    simpa only [neg_one_mul, ← hs] using And.intro hxs hys

private theorem analytic_abs_germ (hx : AnalyticAt ℝ x p) (hp : x p ≠ 0) :
    AnalyticAt ℝ (fun t => |x t|) p := by
  rcases lt_or_gt_of_ne hp with h | h
  · apply hx.neg.congr
    filter_upwards [hx.continuousAt.tendsto.eventually_lt_const h] with t ht
    exact (abs_of_neg ht).symm
  · apply hx.congr
    filter_upwards [hx.continuousAt.tendsto.eventually_const_lt h] with t ht
    exact (abs_of_pos ht).symm

private theorem regular_arc (hx : AnalyticAt ℝ x p) (hy : AnalyticAt ℝ y p)
    (hb : AnalyticOnNhd ℝ b (Ioo (-r) r)) (hr : 0 < r)
    (hq : 0 < q) (ha : a = 1 ∨ a = -1) (hp : x p ≠ 0) (hbound : |x p| < r ^ q)
    (h : ∃ᶠ t in 𝓝[≠] p, OnArc b a q r (x t) (y t)) :
    ∀ᶠ t in 𝓝 p, OnArc b a q r (x t) (y t) := by
  let ρ : ℝ → ℝ := fun t => |x t| ^ ((q : ℝ)⁻¹)
  have hp' : 0 < |x p| := abs_pos.mpr hp
  have hab := analytic_abs_germ hx hp
  have hρ : AnalyticAt ℝ ρ p := by
    have hlog : AnalyticAt ℝ (fun t => Real.log |x t| * ((q : ℝ)⁻¹)) p :=
      (hab.log hp').mul analyticAt_const
    apply hlog.rexp.congr
    filter_upwards [hab.continuousAt.tendsto.eventually_const_lt hp'] with t ht
    exact (Real.rpow_def_of_pos ht _).symm
  have he (t : ℝ) : 0 ≤ ρ t ∧ ρ t ^ q = |x t| :=
    ⟨Real.rpow_nonneg (abs_nonneg _) _, Real.rpow_inv_natCast_pow (abs_nonneg _) hq.ne'⟩
  obtain ⟨d, hd, hfreq⟩ := arc_sign ha hq (Eventually.of_forall he) h
  let s : ℝ → ℝ := fun t => d * ρ t
  have hs : AnalyticAt ℝ s p := analyticAt_const.mul hρ
  have hsmall : |s p| < r := by
    have hlt := (pow_lt_pow_iff_left₀ (he p).1 hr.le hq.ne').mp
      ((he p).2.trans_lt hbound)
    unfold s
    rw [abs_mul, show |d| = 1 by rcases hd with rfl | rfl <;> simp, one_mul,
      abs_of_nonneg (he p).1]
    exact hlt
  have hxx : AnalyticAt ℝ (fun t => a * s t ^ q) p := analyticAt_const.mul (hs.pow q)
  have hyy : AnalyticAt ℝ (fun t => b (s t)) p := (hb _ (abs_lt.mp hsmall)).comp hs
  filter_upwards [analytic_transfer hx hxx (hfreq.mono fun _ h' => h'.1),
    analytic_transfer hy hyy (hfreq.mono fun _ h' => h'.2),
    hs.continuousAt.abs.tendsto.eventually_lt_const hsmall] with t hxt hyt ht
  exact ⟨s t, ht, hxt, hyt⟩

/-- Descent along a common ramified parameter. Its first exponent
must be odd, since otherwise the second component would factor
through an even germ. -/
private theorem ramified_arc {Q K : ℕ} {d : ℝ}
    (hx : AnalyticAt ℝ x 0) (hy : AnalyticAt ℝ y 0)
    (hb : AnalyticOnNhd ℝ b (Ioo (-r) r)) (hr : 0 < r)
    (hQ : 0 < Q) (hK : 0 < K) (hpar : Even Q → Odd K) (hd : d = 1 ∨ d = -1)
    (hasym : Even Q → ¬ ∀ᶠ t in 𝓝 (0 : ℝ), b t = b (-t))
    (h : ∃ᶠ t in 𝓝[≠] (0 : ℝ),
      x (t ^ Q) = a * (d * t ^ K) ^ q ∧ y (t ^ Q) = b (d * t ^ K)) :
    ∀ᶠ t in 𝓝 (0 : ℝ), OnArc b a q r (x t) (y t) := by
  have hpow : AnalyticAt ℝ (fun t : ℝ => t ^ Q) 0 := analyticAt_id.pow Q
  have hs : AnalyticAt ℝ (fun t : ℝ => d * t ^ K) 0 :=
    analyticAt_const.mul (analyticAt_id.pow K)
  have hs0 : d * (0 : ℝ) ^ K = 0 := by rw [zero_pow hK.ne', mul_zero]
  have hcx := hx.comp_of_eq hpow (zero_pow hQ.ne')
  have hcy := hy.comp_of_eq hpow (zero_pow hQ.ne')
  have hax : AnalyticAt ℝ (fun t : ℝ => a * (d * t ^ K) ^ q) 0 :=
    analyticAt_const.mul (hs.pow q)
  have hay : AnalyticAt ℝ (fun t : ℝ => b (d * t ^ K)) 0 :=
    (hb 0 ⟨neg_neg_of_pos hr, hr⟩).comp_of_eq hs hs0
  have he : ∀ᶠ t in 𝓝 (0 : ℝ), x (t ^ Q) = a * (d * t ^ K) ^ q :=
    analytic_transfer hcx hax (h.mono fun _ ht => ht.1)
  have hf : ∀ᶠ t in 𝓝 (0 : ℝ), y (t ^ Q) = b (d * t ^ K) :=
    analytic_transfer hcy hay (h.mono fun _ ht => ht.2)
  have hodd : Odd Q := by
    apply Nat.not_even_iff_odd.mp
    intro hEven
    apply hasym hEven
    have hsym := even_branch_of_power (c := y) (b := fun t => b (d * t))
      hEven (hpar hEven) hf
    filter_upwards [hsym] with t ht
    rcases hd with h1 | h1
    · simpa only [h1, one_mul] using ht
    · simpa only [h1, neg_one_mul, neg_neg] using ht.symm
  have hsmall : ∀ᶠ t in 𝓝 (0 : ℝ), |d * t ^ K| < r :=
    hs.continuousAt.abs.tendsto.eventually_lt_const (by simpa only [hs0, abs_zero] using hr)
  filter_upwards [odd_root_near hodd (hsmall.and (he.and hf))] with t ht
  obtain ⟨s, rfl, hs', h1, h2⟩ := ht
  exact ⟨d * s ^ K, hs', h1, h2⟩

private theorem singular_arc (hx : AnalyticAt ℝ x p) (hy : AnalyticAt ℝ y p)
    (hb : AnalyticOnNhd ℝ b (Ioo (-r) r)) (hr : 0 < r)
    (hq : 0 < q) (ha : a = 1 ∨ a = -1) (hp : x p = 0)
    (hne : ¬ ∀ᶠ t in 𝓝 p, x t = x p)
    (hasym : Even q → ¬ ∀ᶠ t in 𝓝 (0 : ℝ), b t = b (-t))
    (h : ∃ᶠ t in 𝓝[≠] p, OnArc b a q r (x t) (y t)) :
    ∀ᶠ t in 𝓝 p, OnArc b a q r (x t) (y t) := by
  obtain ⟨k, A, u, v, hk, hA, hu, hv, hup, hv0, hleft, _, hpow, _⟩ :=
    power_chart hx hne
  obtain ⟨Q, K, hcop, heq, hek⟩ := Nat.exists_coprime q k
  have hQ : 0 < Q := Nat.pos_of_ne_zero fun he =>
    hq.ne' (heq.trans (by rw [he, zero_mul]))
  have hK : 0 < K := Nat.pos_of_ne_zero fun he =>
    hk.ne' (hek.trans (by rw [he, zero_mul]))
  have hpar : Even Q → Odd K := by
    intro hev
    apply Nat.not_even_iff_odd.mp
    intro hev'
    have := Nat.eq_one_of_dvd_coprimes hcop
      (even_iff_two_dvd.mp hev) (even_iff_two_dvd.mp hev')
    omega
  have hnot : Even Q → ¬ ∀ᶠ t in 𝓝 (0 : ℝ), b t = b (-t) := by
    intro hev
    apply hasym
    rw [heq]
    exact hev.mul_right _
  let w := fun t => |u t| ^ ((Q : ℝ)⁻¹)
  have hw (t : ℝ) : 0 ≤ w t ∧ w t ^ Q = |u t| :=
    ⟨Real.rpow_nonneg (abs_nonneg _) _, Real.rpow_inv_natCast_pow (abs_nonneg _) hQ.ne'⟩
  have hwt : Tendsto w (𝓝[≠] p) (𝓝[≠] (0 : ℝ)) := by
    have hwc : ContinuousAt w p :=
      hu.continuousAt.abs.rpow_const (Or.inr (by positivity))
    have hw0 : w p = 0 := by
      unfold w
      rw [hup, abs_zero, Real.zero_rpow (by positivity : ((Q : ℝ)⁻¹) ≠ 0)]
    apply tendsto_nhdsWithin_iff.mpr
    refine ⟨?_, ?_⟩
    · exact (show Tendsto w (𝓝 p) (𝓝 0) by rw [← hw0]; exact hwc.tendsto).mono_left
        nhdsWithin_le_nhds
    filter_upwards [hleft.filter_mono nhdsWithin_le_nhds, self_mem_nhdsWithin] with t ht ht'
    change t ≠ p at ht'
    change w t ≠ 0
    intro he
    have hut : u t = 0 := abs_eq_zero.mp (by rw [← (hw t).2, he, zero_pow hQ.ne'])
    exact ht' (ht.symm.trans ((congrArg v hut).trans hv0))
  have hρ : ∀ᶠ t in 𝓝[≠] p, 0 ≤ w t ^ K ∧ (w t ^ K) ^ q = |x t| := by
    filter_upwards [hpow.filter_mono nhdsWithin_le_nhds] with t ht
    refine ⟨pow_nonneg (hw t).1 _, ?_⟩
    have hprod : K * q = Q * k := by
      calc
        K * q = K * (Q * q.gcd k) := congrArg (K * ·) heq
        _ = Q * (K * q.gcd k) := by ring
        _ = Q * k := congrArg (Q * ·) hek.symm
    rw [← pow_mul, hprod, pow_mul, (hw t).2, ht, hp, zero_add, abs_mul, abs_pow,
      show |A| = 1 by rcases hA with rfl | rfl <;> simp, one_mul]
  obtain ⟨d, hd, hf⟩ := arc_sign (ρ := fun t => w t ^ K) ha hq hρ h
  obtain ⟨e, he, hmatch⟩ : ∃ e : ℝ, (e = 1 ∨ e = -1) ∧
      ∃ᶠ t in 𝓝[≠] p, x (v (e * w t ^ Q)) = a * (d * w t ^ K) ^ q ∧
        y (v (e * w t ^ Q)) = b (d * w t ^ K) := by
    apply pick_sign (P := fun e t => x (v (e * w t ^ Q)) = a * (d * w t ^ K) ^ q ∧
      y (v (e * w t ^ Q)) = b (d * w t ^ K))
    apply (hf.and_eventually (hleft.filter_mono nhdsWithin_le_nhds)).mono
    rintro t ⟨ht, hi⟩
    rcases le_total 0 (u t) with hut | hut
    · left
      simpa only [one_mul, (hw t).2, abs_of_nonneg hut, hi] using ht
    · right
      simpa only [neg_one_mul, (hw t).2, abs_of_nonpos hut, neg_neg, hi] using ht
  have hv' : AnalyticAt ℝ (fun s => v (e * s)) 0 :=
    hv.comp_of_eq (f := fun s : ℝ => e * s) (analyticAt_const.mul analyticAt_id) (mul_zero e)
  have hv0' : v (e * 0) = p := by rw [mul_zero, hv0]
  have ht := ramified_arc (x := fun s => x (v (e * s))) (y := fun s => y (v (e * s)))
    (a := a) (q := q) (hx.comp_of_eq hv' hv0') (hy.comp_of_eq hv' hv0') hb hr
    hQ hK hpar hd hnot (hwt.frequently hmatch)
  have hu' : Tendsto (fun t => e * u t) (𝓝 p) (𝓝 0) := by
    have hcu : ContinuousAt (fun t => e * u t) p := continuousAt_const.mul hu.continuousAt
    simpa only [hup, mul_zero] using hcu.tendsto
  filter_upwards [hu'.eventually ht, hleft] with t ht' hi
  have he2 : e * e = 1 := by rcases he with rfl | rfl <;> norm_num
  simpa only [← mul_assoc, he2, one_mul, hi] using ht'

/-- Once an analytic parametrized path enters the given branch on a germ,
it remains there along the segment for as long as the coordinate bound
holds. An even branch exponent is allowed when opposite parameters do not
give identical observations as germs. -/
theorem propagate_segment (hx : AnalyticOnNhd ℝ x (Icc 0 1)) (hy : AnalyticOnNhd ℝ y (Icc 0 1))
    (hb : AnalyticOnNhd ℝ b (Ioo (-r) r)) (hr : 0 < r) (hq : 0 < q)
    (ha : a = 1 ∨ a = -1) (hasym : Even q → ¬ ∀ᶠ t in 𝓝 (0 : ℝ), b t = b (-t))
    (hbound : ∀ t ∈ Icc (0 : ℝ) 1, |x t| < r ^ q)
    (hstart : ∀ᶠ t in 𝓝[>] (0 : ℝ), OnArc b a q r (x t) (y t))
    (hne : x 0 ≠ 0) : OnArc b a q r (x 1) (y 1) := by
  let S := {t | OnArc b a q r (x t) (y t)}
  have zeroI : (0:ℝ) ∈ Icc (0:ℝ) 1 := left_mem_Icc.mpr zero_le_one
  have hf : ∃ᶠ t in 𝓝[≠] (0:ℝ), OnArc b a q r (x t) (y t) :=
    hstart.frequently.filter_mono (nhdsGT_le_nhdsNE 0)
  have h0 : (0 : ℝ) ∈ interior S := mem_interior_iff_mem_nhds.mpr
    (regular_arc (hx _ zeroI) (hy _ zeroI) hb hr hq ha hne (hbound _ zeroI) hf)
  have hclosed : closure (interior S) ∩ Icc (0 : ℝ) 1 ⊆ interior S := by
    rintro p ⟨hp, hp'⟩
    by_cases hi : p ∈ interior S
    · exact hi
    have hfreq : ∃ᶠ t in 𝓝[≠] p, OnArc b a q r (x t) (y t) := by
      apply frequently_nhdsWithin_iff.mpr
      apply (mem_closure_iff_frequently.mp hp).mono
      intro t ht
      exact ⟨(show t ∈ S from interior_subset ht), fun he => hi (he ▸ ht)⟩
    apply mem_interior_iff_mem_nhds.mpr
    by_cases he : x p = 0
    · have hn : ¬ ∀ᶠ t in 𝓝 p, x t = x p := by
        intro h
        have hz : x =ᶠ[𝓝 p] 0 := by
          change ∀ᶠ t in 𝓝 p, x t = 0
          simpa only [he] using h
        exact hne (hx.eqOn_zero_of_preconnected_of_eventuallyEq_zero
          isPreconnected_Icc hp' hz zeroI)
      exact singular_arc (hx p hp') (hy p hp') hb hr hq ha he hn hasym hfreq
    · exact regular_arc (hx p hp') (hy p hp') hb hr hq ha he (hbound p hp')
        hfreq
  have hsub := isPreconnected_Icc.subset_of_closure_inter_subset isOpen_interior
    ⟨0, left_mem_Icc.mpr zero_le_one, h0⟩ hclosed
  change (1 : ℝ) ∈ S
  exact interior_subset (hsub (right_mem_Icc.mpr zero_le_one))

/-- Whole-line version of the preceding propagation lemma. -/
theorem propagate (hx : AnalyticOnNhd ℝ x univ) (hy : AnalyticOnNhd ℝ y univ)
    (hb : AnalyticOnNhd ℝ b (Ioo (-r) r)) (hr : 0 < r) (hq : 0 < q)
    (ha : a = 1 ∨ a = -1) (hasym : Even q → ¬ ∀ᶠ t in 𝓝 (0 : ℝ), b t = b (-t))
    (hbound : ∀ t ∈ Icc (0 : ℝ) 1, |x t| < r ^ q)
    (hstart : ∀ᶠ t in 𝓝 (0 : ℝ), OnArc b a q r (x t) (y t))
    (hne : x 0 ≠ 0) : OnArc b a q r (x 1) (y 1) := by
  exact propagate_segment (hx.mono (subset_univ _)) (hy.mono (subset_univ _))
    hb hr hq ha hasym hbound (hstart.filter_mono nhdsWithin_le_nhds) hne

end PhaseScan

namespace PhaseScan

open Filter Set Topology Metric

private theorem nonconstant_germ {x : ℝ → ℝ} (hx : AnalyticOnNhd ℝ x (Icc 0 1))
    (hne : x 1 ≠ x 0) : ¬ ∀ᶠ t in 𝓝 (0 : ℝ), x t = x 0 := by
  intro h
  have hc : AnalyticOnNhd ℝ (fun _ : ℝ => x 0) (Icc 0 1) := fun _ _ => analyticAt_const
  exact hne (hx.eqOn_of_preconnected_of_eventuallyEq hc isPreconnected_Icc
    (left_mem_Icc.mpr zero_le_one) h (right_mem_Icc.mpr zero_le_one))

theorem regular_on_punctured_line {x : ℝ → ℝ} (hx : AnalyticOnNhd ℝ x (Icc 0 1))
    (hne : x 1 ≠ x 0) :
    ∀ᶠ t in 𝓝[≠] (0 : ℝ), x t ≠ x 0 ∧ deriv x t ≠ 0 := by
  have h := nonconstant_germ hx hne
  have hd : ¬ ∀ᶠ t in 𝓝 (0 : ℝ), deriv x t = 0 := by
    intro he
    obtain ⟨r, hr, hb⟩ := Metric.mem_nhds_iff.mp
      (he.and (hx 0 (left_mem_Icc.mpr zero_le_one)).eventually_analyticAt)
    apply h
    filter_upwards [ball_mem_nhds (0 : ℝ) hr] with t ht
    apply isOpen_ball.is_const_of_deriv_eq_zero (convex_ball _ _).isPreconnected
      _ _ ht (mem_ball_self hr)
    · exact fun _ hs => (hb hs).2.differentiableAt.differentiableWithinAt
    · exact fun _ hs => (hb hs).1
  have ha := hx 0 (left_mem_Icc.mpr zero_le_one)
  have hn : ∀ᶠ t in 𝓝[≠] (0 : ℝ), x t ≠ x 0 :=
    (ha.eventually_eq_or_eventually_ne (g := fun _ => x 0) analyticAt_const).resolve_left h
  exact hn.and (ha.deriv.eventually_eq_zero_or_eventually_ne_zero.resolve_left hd)

/-- Parametrize one line and reduce all common even powers. -/
theorem line_arc {x y : ℝ → ℝ} (hx : AnalyticOnNhd ℝ x (Icc 0 1))
    (hy : AnalyticAt ℝ y 0) (hne : x 1 ≠ x 0) :
    ∃ (b : ℝ → ℝ) (a r : ℝ) (q : ℕ),
      AnalyticOnNhd ℝ b (Ioo (-r) r) ∧ 0 < r ∧ 0 < q ∧ (a = 1 ∨ a = -1) ∧
      (Even q → ¬ ∀ᶠ t in 𝓝 (0 : ℝ), b t = b (-t)) ∧
      ∀ᶠ t in 𝓝 (0 : ℝ), OnArc b a q r (x t - x 0) (y t) := by
  obtain ⟨k, a, u, v, hk, ha, hu, hv, hu0, hv0, hl, _, hpow, _⟩ :=
    power_chart (hx 0 (left_mem_Icc.mpr zero_le_one)) (nonconstant_germ hx hne)
  have hyv : AnalyticAt ℝ (y ∘ v) 0 :=
    (show AnalyticAt ℝ y (v 0) by rw [hv0]; exact hy).comp hv
  obtain ⟨q, m, b, hq, hm, hkq, hb, hirr, hfac⟩ := reduced_arc hk hyv
  obtain ⟨r, hr, hball⟩ := Metric.mem_nhds_iff.mp hb.eventually_analyticAt
  have hb' : AnalyticOnNhd ℝ b (Ioo (-r) r) := by
    intro s hs
    exact hball (show s ∈ ball (0 : ℝ) r by
      rw [mem_ball, Real.dist_eq, sub_zero]; exact abs_lt.mpr hs)
  refine ⟨b, a, r, q, hb', hr, hq, ha, hirr, ?_⟩
  have ht : Tendsto u (𝓝 0) (𝓝 0) := by
    have h := hu.continuousAt.tendsto
    rw [hu0] at h
    exact h
  have hsmall : ∀ᶠ t in 𝓝 (0 : ℝ), |u t ^ m| < r :=
    (hu.pow m).continuousAt.abs.tendsto.eventually_lt_const (by
      simpa [hu0, zero_pow hm.ne'] using hr)
  filter_upwards [hsmall, hpow, hl, ht.eventually hfac] with t hsm hx' hl' hf
  refine ⟨u t ^ m, hsm, ?_, ?_⟩
  · rw [hx', hkq, pow_mul, add_sub_cancel_left]
  · simpa only [Function.comp_apply, hl'] using hf

variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] [CompleteSpace E]
variable {B : Set E} {F : E → ℝ × ℝ}

private theorem regular_patch {b : ℝ → ℝ} {a r : ℝ} {q : ℕ}
    (hF : AnalyticOnNhd ℝ F univ) (hi : (interior B).Nonempty)
    (ht : interior (F '' B) = ∅) {g : ℝ → E} {t : ℝ} {v : E} {x₀ : ℝ}
    (hg : AnalyticAt ℝ g t) (dg : HasDerivAt g v t) (hd : deriv (fun s => (F (g s)).1) t ≠ 0)
    (harc : ∀ᶠ s in 𝓝 t, OnArc b a q r ((F (g s)).1 - x₀) (F (g s)).2) :
    ∀ᶠ z in 𝓝 (g t), OnArc b a q r ((F z).1 - x₀) (F z).2 := by
  let X := fun z => (F z).1
  have hf := hF (g t) (mem_univ _)
  have dx : HasDerivAt (X ∘ g) (fderiv ℝ F (g t) v).1 t :=
    hf.differentiableAt.hasFDerivAt.fst.comp_hasDerivAt t dg
  have hv : (fderiv ℝ F (g t) v).1 ≠ 0 := by rw [← dx.deriv]; exact hd
  obtain ⟨V, hV, hfiber⟩ := thin_image_local_graph hF isPreconnected_univ
    (subset_univ B) hi ht univ_mem hv
  have hx : AnalyticAt ℝ X (g t) := ((ContinuousLinearMap.fst ℝ ℝ ℝ).analyticAt _).comp hf
  have hh : HasStrictDerivAt (X ∘ g) (deriv (X ∘ g) t) t := by
    apply AnalyticAt.hasStrictDerivAt
    exact hx.comp hg
  have hmap : map (X ∘ g) (𝓝 t) = 𝓝 (X (g t)) := hh.map_nhds_eq hd
  let A := {s | g s ∈ V ∧ OnArc b a q r ((F (g s)).1 - x₀) (F (g s)).2}
  have ha : A ∈ 𝓝 t := inter_mem (dg.continuousAt.preimage_mem_nhds hV) harc
  have hm : (X ∘ g) '' A ∈ 𝓝 (X (g t)) := by
    rw [← hmap]
    exact image_mem_map ha
  filter_upwards [hV, hx.continuousAt.preimage_mem_nhds hm] with z hz hz'
  obtain ⟨s, ⟨hs, hsa⟩, he⟩ := hz'
  change (F (g s)).1 = (F z).1 at he
  rw [← he, ← hfiber _ hs z hz he]
  exact hsa

omit [CompleteSpace E] in
private theorem segment_transfer {b : ℝ → ℝ} {a r x₀ : ℝ} {q : ℕ}
    (hF : AnalyticOnNhd ℝ F univ)
    (hb : AnalyticOnNhd ℝ b (Ioo (-r) r)) (hr : 0 < r) (hq : 0 < q)
    (ha : a = 1 ∨ a = -1) (hasym : Even q → ¬ ∀ᶠ t in 𝓝 (0 : ℝ), b t = b (-t))
    {V : Set E} (hV : Convex ℝ V) (hbound : ∀ p ∈ V, |(F p).1 - x₀| < r ^ q)
    {w : E} (hw : w ∈ V) (hne : (F w).1 ≠ x₀)
    (hstart : ∀ᶠ z in 𝓝 w, OnArc b a q r ((F z).1 - x₀) (F z).2) :
    ∀ p ∈ V, OnArc b a q r ((F p).1 - x₀) (F p).2 := by
  intro p hp
  let g : ℝ → E := fun t => w + t • (p - w)
  have hg (t : ℝ) : AnalyticAt ℝ g t := analyticAt_const.add (analyticAt_id.smul analyticAt_const)
  have h0 : g 0 = w := by simp [g]
  have h1 : g 1 = p := by simp [g]
  let x := fun t => (F (g t)).1 - x₀
  let y := fun t => (F (g t)).2
  have hx : AnalyticOnNhd ℝ x univ := by
    intro t _
    have hf := (hF (g t) (mem_univ _)).comp (hg t)
    exact (((ContinuousLinearMap.fst ℝ ℝ ℝ).analyticAt _).comp hf).sub analyticAt_const
  have hy : AnalyticOnNhd ℝ y univ := by
    intro t _
    have hf := (hF (g t) (mem_univ _)).comp (hg t)
    exact ((ContinuousLinearMap.snd ℝ ℝ ℝ).analyticAt _).comp hf
  have hs : ∀ t ∈ Icc (0 : ℝ) 1, |x t| < r ^ q := by
    intro t ht
    apply hbound
    have he : g t = (1 - t) • w + t • p := by dsimp [g]; module
    rw [he]
    exact hV hw hp (sub_nonneg.mpr ht.2) ht.1 (by ring)
  have hg0 : Tendsto g (𝓝 0) (𝓝 w) := by
    have h := (hg 0).continuousAt.tendsto
    rw [h0] at h
    exact h
  have hx0 : x 0 ≠ 0 := by simpa only [x, h0, sub_ne_zero] using hne
  have hend := propagate hx hy hb hr hq ha hasym hs (hg0.eventually hstart) hx0
  simpa only [x, y, h1] using hend

/-- A line with nonconstant first coordinate supplies a reduced arc.
One regular neighborhood on that line propagates to a whole ball. -/
theorem local_arc (hF : AnalyticOnNhd ℝ F univ)
    (hi : (interior B).Nonempty) (ht : interior (F '' B) = ∅)
    (hne : ∃ x y, (F x).1 ≠ (F y).1) (p : E) :
    ∃ (b : ℝ → ℝ) (a r : ℝ) (q : ℕ),
      AnalyticOnNhd ℝ b (Ioo (-r) r) ∧ 0 < r ∧ 0 < q ∧ (a = 1 ∨ a = -1) ∧
      (Even q → ¬ ∀ᶠ t in 𝓝 (0 : ℝ), b t = b (-t)) ∧
      ∀ᶠ z in 𝓝 p, OnArc b a q r ((F z).1 - (F p).1) (F z).2 := by
  obtain ⟨w, hw⟩ : ∃ w, (F w).1 ≠ (F p).1 := by
    obtain ⟨z, z', hz⟩ := hne
    by_cases he : (F z).1 = (F p).1
    · exact ⟨z', fun h => hz (he.trans h.symm)⟩
    · exact ⟨z, he⟩
  let v := w - p
  let g : ℝ → E := fun t => p + t • v
  have h0 : g 0 = p := by simp [g]
  have h1 : g 1 = w := by simp [g, v]
  have hg (t : ℝ) : AnalyticAt ℝ g t := analyticAt_const.add (analyticAt_id.smul analyticAt_const)
  let x := fun t => (F (g t)).1
  let y := fun t => (F (g t)).2
  have hx : AnalyticOnNhd ℝ x univ := fun t _ =>
    ((ContinuousLinearMap.fst ℝ ℝ ℝ).analyticAt _).comp ((hF (g t) (mem_univ _)).comp (hg t))
  have hy : AnalyticAt ℝ y 0 :=
    ((ContinuousLinearMap.snd ℝ ℝ ℝ).analyticAt _).comp ((hF (g 0) (mem_univ _)).comp (hg 0))
  have hne' : x 1 ≠ x 0 := by simpa only [x, h0, h1] using hw
  obtain ⟨b, a, r, q, hb, hr, hq, ha, hasym, harc⟩ := line_arc (hx.mono (subset_univ _)) hy hne'
  refine ⟨b, a, r, q, hb, hr, hq, ha, hasym, ?_⟩
  have hsmall : ∀ᶠ z in 𝓝 p, |(F z).1 - (F p).1| < r ^ q :=
    ((hF p (mem_univ p)).continuousAt.fst.sub continuousAt_const).abs.tendsto.eventually_lt_const
      (by simpa using pow_pos hr q)
  obtain ⟨ε, hε, hball⟩ := Metric.mem_nhds_iff.mp hsmall
  have hn : ∀ᶠ t in 𝓝 (0 : ℝ), g t ∈ ball p ε := by
    apply (hg 0).continuousAt.preimage_mem_nhds
    rw [h0]
    exact ball_mem_nhds _ hε
  have hboth := (regular_on_punctured_line (hx.mono (subset_univ _)) hne').and
    (eventually_nhdsWithin_of_eventually_nhds (hn.and (eventually_eventually_nhds.mpr harc)))
  obtain ⟨t, ⟨hxt, hdt⟩, hgt, htarc⟩ := hboth.exists
  have dg : HasDerivAt g v t := by
    simpa [g] using ((hasDerivAt_id' t).smul_const v).const_add p
  have hpatch := regular_patch hF hi ht (hg t) dg hdt htarc
  have hx0 : x 0 = (F p).1 := by simp [x, h0]
  rw [hx0] at hxt hpatch
  exact Filter.mem_of_superset (ball_mem_nhds p hε)
    (fun z hz => segment_transfer hF hb hr hq ha hasym (convex_ball p ε)
      (fun _ h => hball h) hgt hxt hpatch z hz)

end PhaseScan

namespace PhaseScan

open Filter Set Topology

/-- A reduced power parametrization is injective on a small closed interval.
For an even exponent, the competing sign is excluded away from the center
by the isolated zeros theorem for the odd part of the second coordinate. -/
private theorem reduced_injection {b : ℝ → ℝ} {a r : ℝ} {q : ℕ} (c : ℝ)
    (hb : AnalyticAt ℝ b 0) (hr : 0 < r) (hq : 0 < q) (ha : a = 1 ∨ a = -1)
    (hred : Even q → ¬ ∀ᶠ t in 𝓝 (0 : ℝ), b t = b (-t)) :
    ∃ R : ℝ, 0 < R ∧ R < r ∧
      InjOn (fun t : ℝ => (c + a * t ^ q, b t)) (Icc (-R) R) := by
  have hbranch : ∀ᶠ t in 𝓝 (0 : ℝ), Even q → t ≠ 0 → b t ≠ b (-t) := by
    by_cases he : Even q
    · have hn : AnalyticAt ℝ (fun t : ℝ => b (-t)) 0 :=
        hb.comp_of_eq (f := fun t : ℝ => -t) analyticAt_id.neg (neg_zero)
      have hsep := (hb.eventually_eq_or_eventually_ne hn).resolve_left (hred he)
      filter_upwards [eventually_nhdsWithin_iff.mp hsep] with t ht
      exact fun _ hne => ht hne
    · exact Eventually.of_forall (fun _ h => (he h).elim)
  obtain ⟨ε, hε, hsmall⟩ := Metric.eventually_nhds_iff.mp hbranch
  obtain ⟨R, hR, hR'⟩ := exists_between (lt_min hr hε)
  obtain ⟨hr', hε'⟩ := lt_min_iff.mp hR'
  refine ⟨R, hR, hr', ?_⟩
  intro u hu v _ huv
  have ha0 : a ≠ 0 := by rcases ha with rfl | rfl <;> norm_num
  have heq : u ^ q = v ^ q :=
    mul_left_cancel₀ ha0 (add_left_cancel (congrArg Prod.fst huv))
  by_cases he : Even q
  · have hab : |u| = |v| := by
      apply (pow_left_inj₀ (abs_nonneg _) (abs_nonneg _) hq.ne').mp
      rw [← abs_pow, ← abs_pow, heq]
    rcases abs_eq_abs.mp hab with h | h
    · exact h
    have hv : v = -u := by rw [h, neg_neg]
    by_cases h0 : u = 0
    · rw [hv, h0, neg_zero]
    have hs : dist u 0 < ε := by
      rw [Real.dist_eq, sub_zero]
      exact (abs_le.mpr hu).trans_lt hε'
    have hbuv : b u = b v := congrArg Prod.snd huv
    exact (hsmall hs he h0 (hbuv.trans (congrArg b hv))).elim
  · exact (Nat.not_even_iff_odd.mp he).pow_inj.mp heq

/-- The branch parameter of a continuous map is locally continuous, including
at a zero of the leading coordinate. We use a compact interval before
restricting the range to its interior. -/
theorem embedded_param {E : Type*} [TopologicalSpace E] {F : E → ℝ × ℝ} {p : E}
    {b : ℝ → ℝ} {a r : ℝ} {q : ℕ} (hc : Continuous F)
    (hb : AnalyticOnNhd ℝ b (Ioo (-r) r)) (hr : 0 < r) (hq : 0 < q)
    (ha : a = 1 ∨ a = -1) (hred : Even q → ¬ ∀ᶠ t in 𝓝 (0 : ℝ), b t = b (-t))
    (hmem : ∀ᶠ x in 𝓝 p, OnArc b a q r ((F x).1 - (F p).1) (F x).2) :
    ∃ (s : E → ℝ) (R : ℝ), 0 < R ∧ R < r ∧
      InjOn (fun t : ℝ => ((F p).1 + a * t ^ q, b t)) (Ioo (-R) R) ∧
      ∀ᶠ x in 𝓝 p, ContinuousAt s x ∧ s x ∈ Ioo (-R) R ∧
        F x = ((F p).1 + a * (s x) ^ q, b (s x)) := by
  classical
  obtain ⟨R, hR, hr', hinj⟩ := reduced_injection (F p).1
    (hb 0 ⟨neg_neg_of_pos hr, hr⟩) hr hq ha hred
  let K := Icc (-R) R
  let f := fun t : ℝ => ((F p).1 + a * t ^ q, b t)
  have hcont : ContinuousOn f K := by
    have hfirst : Continuous (fun t : ℝ => (F p).1 + a * t ^ q) :=
      continuous_const.add (continuous_const.mul (continuous_id.pow q))
    exact hfirst.continuousOn.prodMk
      (hb.continuousOn.mono (Icc_subset_Ioo (neg_lt_neg hr') hr'))
  have hem : IsClosedEmbedding (K.domRestrict f) :=
    (continuousOn_iff_continuous_domRestrict.mp hcont).isClosedEmbedding hinj.injective
  have hbound : ∀ᶠ x in 𝓝 p, |(F x).1 - (F p).1| < R ^ q :=
    (hc.fst.sub continuous_const).abs.continuousAt.tendsto.eventually_lt_const
      (by simpa using pow_pos hR q)
  let P := fun x : E => OnArc b a q r ((F x).1 - (F p).1) (F x).2 ∧
    |(F x).1 - (F p).1| < R ^ q
  have hchoose (x : E) : ∃ z : K, P x → z.val ∈ Ioo (-R) R ∧ F x = f z.val := by
    by_cases hp : P x
    · obtain ⟨⟨s, _, hs, hs'⟩, hlt⟩ := hp
      have hsR : |s| < R := by
        apply (pow_lt_pow_iff_left₀ (abs_nonneg s) hR.le hq.ne').mp
        rw [hs, abs_mul, show |a| = 1 by rcases ha with rfl | rfl <;> simp,
          one_mul, abs_pow] at hlt
        exact hlt
      refine ⟨⟨s, Ioo_subset_Icc_self (abs_lt.mp hsR)⟩, fun _ => ⟨abs_lt.mp hsR, ?_⟩⟩
      exact Prod.ext (show (F x).1 = (F p).1 + a * s ^ q by linarith only [hs]) hs'
    · exact ⟨⟨0, neg_nonpos.mpr hR.le, hR.le⟩, fun h => (hp h).elim⟩
  choose τ hτ using hchoose
  refine ⟨fun x => (τ x).val, R, hR, hr', hinj.mono Ioo_subset_Icc_self, ?_⟩
  have hP : ∀ᶠ x in 𝓝 p, P x := hmem.and hbound
  filter_upwards [eventually_eventually_nhds.mpr hP] with x hx
  refine ⟨?_, hτ x hx.self_of_nhds⟩
  have hτc : ContinuousAt τ x := by
    apply hem.isInducing.continuousAt_iff.mpr
    apply hc.continuousAt.congr
    filter_upwards [hx] with y hy
    exact (hτ y hy).2
  exact continuous_subtype_val.continuousAt.comp hτc

end PhaseScan

open Filter Topology Set

namespace PhaseScan

noncomputable section

/- Give the coordinate changes the discrete topology. A point of the eventual
cover over x records the choice of one rigid renumbering of the chart at x. -/
private structure Frame where
  slope : ℝ
  shift : ℝ
  sign : slope = 1 ∨ slope = -1

private instance : TopologicalSpace Frame := ⊥
private instance : DiscreteTopology Frame := discreteTopology_bot _

private def Frame.eval (A : Frame) (t : ℝ) := A.slope * t + A.shift

private def Frame.after (A B : Frame) : Frame :=
  ⟨A.slope * B.slope, A.slope * B.shift + A.shift, by
    rcases A.sign with ha|ha <;> rcases B.sign with hb|hb <;> simp [ha, hb]⟩

private theorem Frame.after_eval (A B : Frame) (t : ℝ) :
    (A.after B).eval t = A.eval (B.eval t) := by
  simp only [Frame.after, Frame.eval]
  ring

variable {E : Type*} [MetricSpace E]

/-- The coordinate may turn at a singularity. Local variation suffices
for uniqueness of affine changes, without any local injectivity hypothesis. -/
private theorem Frame.unique {A B : Frame} {x : E} {f : E → ℝ}
    (hv : ∀ c : ℝ, ¬ (∀ᶠ y in 𝓝 x, f y = c))
    (he : ∀ᶠ y in 𝓝 x, A.eval (f y) = B.eval (f y)) : A = B := by
  have ha : A.slope = B.slope := by
    by_contra h
    apply hv ((B.shift - A.shift) / (A.slope - B.slope))
    filter_upwards [he] with y hy
    apply (eq_div_iff (sub_ne_zero.mpr h)).mpr
    simp only [Frame.eval] at hy
    rw [mul_sub, mul_comm (f y) A.slope, mul_comm (f y) B.slope]
    linarith
  have hc : A.shift = B.shift := by
    have hx := he.self_of_nhds
    simpa only [Frame.eval, ha, add_right_inj] using hx
  cases A
  cases B
  congr

private def frameCore (U : E → Set E) (d : E → E → ℝ)
    (hopen : ∀ p, IsOpen (U p)) (hmem : ∀ p, p ∈ U p)
    (T : E → E → Frame)
    (hT : ∀ p q x, x ∈ U p ∩ U q → d p x = (T p q).eval (d q x))
    (hvar : ∀ p x, x ∈ U p → ∀ c : ℝ, ¬ (∀ᶠ y in 𝓝 x, d p y = c)) :
    FiberBundleCore E E Frame where
  baseSet := U
  isOpen_baseSet := hopen
  indexAt := id
  mem_baseSet_at := hmem
  coordChange := fun i j _ A => A.after (T i j)
  coordChange_self := by
    intro i x hx A
    apply Frame.unique (hvar i x hx)
    filter_upwards [(hopen i).mem_nhds hx] with y hy
    rw [Frame.after_eval, ← hT i i y ⟨hy, hy⟩]
  continuousOn_coordChange := by
    intro i j
    exact ((continuous_of_discreteTopology (f := fun A : Frame => A.after (T i j))).comp
      continuous_snd).continuousOn
  coordChange_comp := by
    intro i j k x hx A
    apply Frame.unique (hvar k x hx.2)
    filter_upwards [((hopen i).inter (hopen j) |>.inter (hopen k)).mem_nhds hx] with y hy
    rw [Frame.after_eval, Frame.after_eval, Frame.after_eval, ← hT j k y ⟨hy.1.2, hy.2⟩,
      ← hT i j y hy.1, ← hT i k y ⟨hy.1.1, hy.2⟩]

/-- Simultaneously lift all radial paths from a common point. -/
private theorem radial_section
    (o : E) (H : C(unitInterval × E, E))
    (hstart : ∀ x, H (0,x) = o) (hend : ∀ x, H (1,x) = x) (Z : FiberBundleCore E E Frame) :
    ∃ L : E → Z.TotalSpace, Continuous L ∧ ∀ x, (L x).proj = x := by
  have cov : IsCoveringMap Z.proj := FiberBundle.isCoveringMap (E := Z.Fiber) (F := Frame)
  let v : Frame := ⟨1, 0, Or.inl rfl⟩
  let start : C(E, Z.TotalSpace) := ContinuousMap.const E ⟨o, v⟩
  have h0 (x : E) : H (0, x) = Z.proj (start x) := hstart x
  refine ⟨(cov.liftHomotopy H start h0).curry 1, (ContinuousMap.continuous _), ?_⟩
  intro x
  have h := congrFun (cov.liftHomotopy_lifts H start h0) (1, x)
  change Z.proj (cov.liftHomotopy H start h0 (1, x)) = H (1,x) at h
  rw [hend] at h
  exact h

private theorem fixed_frame (Z : FiberBundleCore E E Frame) (L : E → Z.TotalSpace)
    (hL : Continuous L) (hproj : ∀ x, (L x).proj = x) (p : E)
    (hp : p ∈ Z.baseSet p) (hc : IsPreconnected (Z.baseSet p)) :
    ∃ A : Frame, ∀ x ∈ Z.baseSet p, Z.coordChange (Z.indexAt x) p x (L x).snd = A := by
  have hm : MapsTo L (Z.baseSet p) (Z.localTriv p).source := by
    intro x hx
    rw [Z.mem_localTriv_source, ← Z.baseSet_at, hproj]
    exact hx
  let f := fun x => ((Z.localTriv p) (L x)).2
  have hf : ContinuousOn f (Z.baseSet p) := continuous_snd.comp_continuousOn
    ((Z.localTriv p).continuousOn.comp hL.continuousOn hm)
  have he := (hc.image f hf).subsingleton
  refine ⟨f p, ?_⟩
  intro x hx
  have hfx : f x = f p := he (mem_image_of_mem _ hx) (mem_image_of_mem _ hp)
  rw [← hfx]
  unfold f
  rw [Z.localTriv_apply]
  change Z.coordChange (Z.indexAt x) p x (L x).snd =
    Z.coordChange (Z.indexAt (L x).proj) p (L x).proj (L x).snd
  rw [hproj]

/-- An open cover of a contractible space by connected coordinate domains,
with nonconstant germs and rigid changes, admits a single real coordinate.
The signs and shifts are fixed on each entire chart. -/
theorem glue_relative (U : E → Set E) (d : E → E → ℝ)
    (hopen : ∀ p, IsOpen (U p)) (hmem : ∀ p, p ∈ U p)
    (hconv : ∀ p, IsPreconnected (U p))
    (o : E) (H : C(unitInterval × E, E))
    (hstart : ∀ x, H (0,x) = o) (hend : ∀ x, H (1,x) = x)
    (hcont : ∀ p, ContinuousOn (d p) (U p))
    (htrans : ∀ p q, ∃ a c : ℝ, (a = 1 ∨ a = -1) ∧ ∀ x ∈ U p ∩ U q,
      d p x = a * d q x + c)
    (hvar : ∀ p x, x ∈ U p → ∀ c : ℝ, ¬ (∀ᶠ y in 𝓝 x, d p y = c)) :
    ∃ g : E → ℝ, Continuous g ∧ ∀ p, ∃ a c : ℝ, (a = 1 ∨ a = -1) ∧
      ∀ x ∈ U p, g x = a * d p x + c := by
  classical
  have ht : ∀ p q, ∃ A : Frame, ∀ x ∈ U p ∩ U q, d p x = A.eval (d q x) := by
    intro p q
    obtain ⟨a, c, ha, he⟩ := htrans p q
    exact ⟨⟨a, c, ha⟩, he⟩
  choose T hT using ht
  let Z := frameCore U d hopen hmem T hT hvar
  obtain ⟨L, hL, hproj⟩ := radial_section o H hstart hend Z
  let g := fun x => Frame.eval (L x).snd (d x x)
  have charts (p : E) : ∃ a c : ℝ, (a = 1 ∨ a = -1) ∧
      ∀ x ∈ U p, g x = a * d p x + c := by
    obtain ⟨A, hA⟩ := fixed_frame Z L hL hproj p (hmem p) (hconv p)
    refine ⟨A.slope, A.shift, A.sign, ?_⟩
    intro x hx
    have he : Frame.after (L x).snd (T x p) = A := hA x hx
    change Frame.eval (L x).snd (d x x) = A.eval (d p x)
    rw [hT x p x ⟨hmem x, hx⟩]
    exact (Frame.after_eval (L x).snd (T x p) (d p x)).symm.trans
      (congrArg (fun B : Frame => B.eval (d p x)) he)
  refine ⟨g, continuous_iff_continuousAt.mpr ?_, charts⟩
  intro p
  obtain ⟨a, c, _, he⟩ := charts p
  have hn := (hopen p).mem_nhds (hmem p)
  have hcp : ContinuousAt (fun x => a * d p x + c) p :=
    (continuousAt_const.mul ((hcont p).continuousAt hn)).add continuousAt_const
  apply hcp.congr_of_eventuallyEq
  filter_upwards [hn] with x hx
  exact he x hx

end

end PhaseScan

open Filter Topology Set Metric

namespace PhaseScan

variable {E : Type*} [MetricSpace E]

/-- Two centered real functions with the same absolute value and the same
fibers agree up to one sign. If both signs occur away from zero, the images of
|f+g| and |f-g| contain a common positive value by the intermediate value theorem.
Its two preimages agree in exactly one of the coordinates. -/
private theorem common_sign {S : Set E} (hc : IsPreconnected S)
    {f g : E → ℝ} (hf : ContinuousOn f S) (hg : ContinuousOn g S)
    {x : E} (hx : x ∈ S) (hfx : f x = 0) (hgx : g x = 0)
    (hab : ∀ y ∈ S, |f y| = |g y|)
    (hiff : ∀ y ∈ S, ∀ z ∈ S, f y = f z ↔ g y = g z) :
    (∀ y ∈ S, f y = g y) ∨ (∀ y ∈ S, f y = -g y) := by
  by_cases h : ∀ y ∈ S, f y = g y
  · exact Or.inl h
  right
  obtain ⟨u, hu₀⟩ := not_forall.mp h
  obtain ⟨hu, hne⟩ := Classical.not_imp.mp hu₀
  intro v hv
  by_contra hnv
  let r := min |f u - g u| |f v + g v|
  have hr : 0 < r :=
    lt_min (abs_pos.mpr (sub_ne_zero.mpr hne)) (abs_pos.mpr (by
      intro he
      apply hnv
      linarith))
  have h1 : ContinuousOn (fun z => |f z - g z|) S := (hf.sub hg).abs
  have h2 : ContinuousOn (fun z => |f z + g z|) S := (hf.add hg).abs
  have hlow : |f x - g x| ≤ r := by simpa [hfx, hgx] using hr.le
  have hlow' : |f x + g x| ≤ r := by simpa [hfx, hgx] using hr.le
  obtain ⟨y, hy, hyv⟩ := hc.intermediate_value hx hu h1
    (show r ∈ Icc |f x - g x| |f u - g u| from ⟨hlow, min_le_left _ _⟩)
  obtain ⟨z, hz, hzv⟩ := hc.intermediate_value hx hv h2
    (show r ∈ Icc |f x + g x| |f v + g v| from ⟨hlow', min_le_right _ _⟩)
  change |f y - g y| = r at hyv
  change |f z + g z| = r at hzv
  have hyne : f y ≠ g y := sub_ne_zero.mp (abs_pos.mp (hyv.symm ▸ hr))
  have hyneg := (abs_eq_abs.mp (hab y hy)).resolve_left hyne
  have hzeq := (abs_eq_abs.mp (hab z hz)).resolve_right (by
    intro he
    rw [he, neg_add_cancel, abs_zero] at hzv
    exact hr.ne hzv)
  rcases abs_eq_abs.mp (hyv.trans hzv.symm) with he | he
  · have hsame : f y = f z := by linarith
    have hs := (hiff y hy z hz).mp hsame
    exact hyne (hsame.trans (hzeq.trans hs.symm))
  · have hsame : g y = g z := by linarith
    have hs := (hiff y hy z hz).mpr hsame
    exact hyne (hs.trans (hzeq.trans hsame.symm))

/-- The metric comparison is only with the center of each germ. -/
private theorem germ_rigid (ballconn : ∀ p : E, ∀ r : ℝ, IsPreconnected (ball p r)) {S : Set E} (ho : IsOpen S)
    {f g : E → ℝ} (hf : ContinuousOn f S) (hg : ContinuousOn g S)
    (hiff : ∀ y ∈ S, ∀ z ∈ S, f y = f z ↔ g y = g z)
    {x : E} (hx : x ∈ S)
    (hd : ∀ᶠ y in 𝓝 x, |f y - f x| = |g y - g x|) :
    ∃ a c : ℝ, (a = 1 ∨ a = -1) ∧ ∀ᶠ y in 𝓝 x, f y = a * g y + c := by
  have hm : ∀ᶠ y in 𝓝 x, y ∈ S ∧ |f y - f x| = |g y - g x| :=
    (show ∀ᶠ y in 𝓝 x, y ∈ S from ho.mem_nhds hx).and hd
  obtain ⟨r, hr, hb⟩ := Metric.mem_nhds_iff.mp hm
  have hs : ball x r ⊆ S := fun y hy => (hb hy).1
  have hf' : ContinuousOn (fun y => f y - f x) (ball x r) :=
    (hf.mono hs).sub continuousOn_const
  have hg' : ContinuousOn (fun y => g y - g x) (ball x r) :=
    (hg.mono hs).sub continuousOn_const
  have he : ∀ y ∈ ball x r, ∀ z ∈ ball x r,
      f y - f x = f z - f x ↔ g y - g x = g z - g x := by
    intro y hy z hz
    rw [sub_left_inj, sub_left_inj]
    exact hiff y (hs hy) z (hs hz)
  rcases common_sign (ballconn x r) hf' hg'
      (mem_ball_self hr) (sub_self _) (sub_self _) (fun _ hy => (hb hy).2) he with h|h
  · refine ⟨1, f x - g x, Or.inl rfl, ?_⟩
    filter_upwards [ball_mem_nhds x hr] with y hy
    have hy' : f y - f x = g y - g x := h y hy
    linarith
  · refine ⟨-1, f x + g x, Or.inr rfl, ?_⟩
    filter_upwards [ball_mem_nhds x hr] with y hy
    have hy' : f y - f x = -(g y - g x) := h y hy
    linarith

/-- A rigid relation on every germ persists on the whole connected overlap. -/
private theorem persist_rigid {S : Set E} (ho : IsOpen S) (hc : IsPreconnected S)
    {f g : E → ℝ}
    (hl : ∀ x ∈ S, ∃ a c : ℝ, (a = 1 ∨ a = -1) ∧ ∀ᶠ y in 𝓝 x, f y = a * g y + c)
    (hv : ∀ x ∈ S, ∀ c : ℝ, ¬ (∀ᶠ y in 𝓝 x, g y = c)) :
    ∃ a c : ℝ, (a = 1 ∨ a = -1) ∧ ∀ x ∈ S, f x = a * g x + c := by
  rcases S.eq_empty_or_nonempty with hs | ⟨p, hp⟩
  · exact ⟨1, 0, Or.inl rfl, by simp [hs]⟩
  obtain ⟨a, c, ha, he⟩ := hl p hp
  let V := {x | ∀ᶠ y in 𝓝 x, f y = a * g y + c}
  have hoV : IsOpen V := isOpen_setOfPred_eventually_nhds
  have hin : S ⊆ V := by
    apply hc.subset_of_closure_inter_subset hoV ⟨p, hp, he⟩
    intro x hx
    obtain ⟨b, e, _, hb⟩ := hl x hx.2
    have hfr : ∃ᶠ y in 𝓝 x, y ∈ V := mem_closure_iff_frequently.mp hx.1
    obtain ⟨z, hza, hzb, hzs⟩ := (hfr.and_eventually (hb.eventually_nhds.and
      (show ∀ᶠ y in 𝓝 x, y ∈ S from ho.mem_nhds hx.2))).exists
    change ∀ᶠ y in 𝓝 z, f y = a * g y + c at hza
    have hab : a = b := by
      by_contra hn
      apply hv z hzs ((e - c) / (a - b))
      filter_upwards [hza, hzb] with y hy1 hy2
      apply (eq_div_iff (sub_ne_zero.mpr hn)).mpr
      rw [mul_sub, mul_comm (g y) a, mul_comm (g y) b]
      linarith
    have hce : c = e := by
      have hz := hza.self_of_nhds
      rw [hab] at hz
      exact add_left_cancel (hz.symm.trans hzb.self_of_nhds)
    change ∀ᶠ y in 𝓝 x, f y = a * g y + c
    rw [hab, hce]
    exact hb
  refine ⟨a, c, ha, ?_⟩
  intro x hx
  have he' : ∀ᶠ y in 𝓝 x, f y = a * g y + c := hin hx
  exact he'.self_of_nhds

/-- Faithful local scalar parametrizations with common centered distances
develop into one continuous coordinate, up to a rigid change on each chart. -/
theorem develop_relative (F : E → ℝ × ℝ) (U : E → Set E) (d : E → E → ℝ)
    (hopen : ∀ p, IsOpen (U p)) (hmem : ∀ p, p ∈ U p)
    (hconv : ∀ p q, IsPreconnected (U p ∩ U q))
    (ballconn : ∀ p : E, ∀ r : ℝ, IsPreconnected (ball p r))
    (o : E) (H : C(unitInterval × E, E))
    (hstart : ∀ x, H (0,x) = o) (hend : ∀ x, H (1,x) = x)
    (hcont : ∀ p, ContinuousOn (d p) (U p))
    (hfaith : ∀ p, ∀ x ∈ U p, ∀ y ∈ U p, d p x = d p y ↔ F x = F y)
    (hdist : ∀ p, ∀ x ∈ U p, ∀ᶠ y in 𝓝 x, |d p y - d p x| = |(F y).1 - (F x).1|)
    (hvar : ∀ p x, x ∈ U p → ∀ c : ℝ, ¬ (∀ᶠ y in 𝓝 x, d p y = c)) :
    ∃ g : E → ℝ, Continuous g ∧ ∀ p, ∃ a c : ℝ, (a = 1 ∨ a = -1) ∧
      ∀ x ∈ U p, g x = a * d p x + c := by
  apply glue_relative U d hopen hmem (fun p => by simpa using hconv p p) o H hstart hend hcont _ hvar
  intro p q
  have ho := (hopen p).inter (hopen q)
  have hc := hconv p q
  refine persist_rigid ho hc ?_ (fun x hx => hvar q x hx.2)
  intro x hx
  apply germ_rigid ballconn ho ((hcont p).mono inter_subset_left) ((hcont q).mono inter_subset_right)
    _ hx
  · filter_upwards [hdist p x hx.1, hdist q x hx.2] with y hy1 hy2
    exact hy1.trans hy2.symm
  · intro y hy z hz
    exact (hfaith p y hy.1 z hz.1).trans (hfaith q y hy.2 z hz.2).symm

end PhaseScan

namespace PhaseScan
variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]

theorem glue_coordinates (U : E → Set E) (d : E → E → ℝ)
    (hopen : ∀ p, IsOpen (U p)) (hmem : ∀ p, p ∈ U p)
    (hconv : ∀ p, Convex ℝ (U p))
    (hcont : ∀ p, ContinuousOn (d p) (U p))
    (htrans : ∀ p q, ∃ a c : ℝ, (a = 1 ∨ a = -1) ∧ ∀ x ∈ U p ∩ U q,
      d p x = a * d q x + c)
    (hvar : ∀ p x, x ∈ U p → ∀ c : ℝ, ¬ (∀ᶠ y in 𝓝 x, d p y = c)) :
    ∃ g : E → ℝ, Continuous g ∧ ∀ p, ∃ a c : ℝ, (a = 1 ∨ a = -1) ∧
      ∀ x ∈ U p, g x = a * d p x + c := by
  let H : C(unitInterval × E, E) :=
    ⟨fun u => (u.1 : ℝ) • u.2, (continuous_subtype_val.comp continuous_fst).smul continuous_snd⟩
  exact glue_relative U d hopen hmem (fun p => (hconv p).isPreconnected) 0 H
    (fun x => zero_smul ℝ x) (fun x => one_smul ℝ x) hcont htrans hvar

theorem develop_coordinates (F : E → ℝ × ℝ) (U : E → Set E) (d : E → E → ℝ)
    (hopen : ∀ p, IsOpen (U p)) (hmem : ∀ p, p ∈ U p)
    (hconv : ∀ p, Convex ℝ (U p))
    (hcont : ∀ p, ContinuousOn (d p) (U p))
    (hfaith : ∀ p, ∀ x ∈ U p, ∀ y ∈ U p, d p x = d p y ↔ F x = F y)
    (hdist : ∀ p, ∀ x ∈ U p, ∀ᶠ y in 𝓝 x, |d p y - d p x| = |(F y).1 - (F x).1|)
    (hvar : ∀ p x, x ∈ U p → ∀ c : ℝ, ¬ (∀ᶠ y in 𝓝 x, d p y = c)) :
    ∃ g : E → ℝ, Continuous g ∧ ∀ p, ∃ a c : ℝ, (a = 1 ∨ a = -1) ∧
      ∀ x ∈ U p, g x = a * d p x + c := by
  let H : C(unitInterval × E, E) :=
    ⟨fun u => (u.1 : ℝ) • u.2, (continuous_subtype_val.comp continuous_fst).smul continuous_snd⟩
  exact develop_relative F U d hopen hmem
    (fun p q => ((hconv p).inter (hconv q)).isPreconnected)
    (fun p r => (convex_ball p r).isPreconnected) 0 H (fun x => zero_smul ℝ x)
    (fun x => one_smul ℝ x) hcont hfaith hdist hvar

end PhaseScan

namespace PhaseScan
open Filter Topology Set Metric

noncomputable def sp (n : ℕ) (t : ℝ) := if 0 ≤ t then t^n else -((-t)^n)

theorem sp_nonneg {n : ℕ} {t : ℝ} (ht : 0 ≤ t) : sp n t = t^n := if_pos ht

theorem sp_zero {n : ℕ} (hn : 0 < n) : sp n 0 = 0 := by
  rw [sp_nonneg le_rfl, zero_pow hn.ne']

theorem sp_neg {n : ℕ} (hn : 0 < n) (t : ℝ) : sp n (-t) = -sp n t := by
  rcases lt_trichotomy 0 t with h | rfl | h
  · simp [sp, h.le, not_le.mpr (neg_neg_of_pos h)]
  · simp [sp_zero hn]
  · simp [sp, h.le, h.not_ge]

theorem sp_abs {n : ℕ} (t : ℝ) : |sp n t| = |t|^n := by
  unfold sp
  split <;> simp [abs_pow]

theorem sp_mono {n : ℕ} (hn : 0 < n) : StrictMono (sp n) := by
  intro x y h
  by_cases hx : 0 ≤ x
  · rw [sp_nonneg hx, sp_nonneg (hx.trans h.le)]
    exact pow_lt_pow_left₀ h hx hn.ne'
  rw [sp, if_neg hx]
  have hx' : 0 < -x := neg_pos.mpr (not_le.mp hx)
  by_cases hy : 0 ≤ y
  · rw [sp_nonneg hy]
    exact (neg_neg_of_pos (pow_pos hx' n)).trans_le (pow_nonneg hy n)
  rw [sp, if_neg hy]
  exact neg_lt_neg (pow_lt_pow_left₀ (neg_lt_neg h) (neg_nonneg.mpr (not_le.mp hy).le) hn.ne')

theorem sp_surj {n : ℕ} (hn : 0 < n) : Function.Surjective (sp n) := by
  have h (y : ℝ) (hy : 0 ≤ y) : ∃ x, sp n x = y := by
    exact ⟨y ^ (n:ℝ)⁻¹, (sp_nonneg (Real.rpow_nonneg hy _)).trans
      (Real.rpow_inv_natCast_pow hy hn.ne')⟩
  intro y
  rcases le_total 0 y with hy | hy
  · exact h y hy
  obtain ⟨x, hx⟩ := h (-y) (neg_nonneg.mpr hy)
  exact ⟨-x, by rw [sp_neg hn, hx, neg_neg]⟩

noncomputable def powerIso {n : ℕ} (hn : 0 < n) : ℝ ≃o ℝ :=
  StrictMono.orderIsoOfSurjective _ (sp_mono hn) (sp_surj hn)

theorem sp_cont {n : ℕ} (hn : 0 < n) : Continuous (sp n) := (powerIso hn).continuous

theorem sp_one (t : ℝ) : sp 1 t = t := by
  unfold sp
  split <;> simp

theorem sp_of_sign {a : ℝ} (ha : a = 1 ∨ a = -1) {n : ℕ} (hn : 0 < n) (t : ℝ) :
    sp n (a * t) = a * sp n t := by
  rcases ha with rfl|rfl
  · simp
  · simp only [neg_one_mul, sp_neg hn]

theorem sp_local {n : ℕ} (_hn : 0 < n) {x : ℝ} (hx : x ≠ 0) :
    ∃ a : ℝ, (a = 1 ∨ a = -1) ∧ ∀ᶠ t in 𝓝 x, sp n t = a * t^n := by
  rcases lt_or_gt_of_ne hx with h|h
  · refine ⟨-((-1:ℝ)^n), ?_, ?_⟩
    · rcases Nat.even_or_odd n with he|ho
      · right; rw [he.neg_pow, one_pow]
      · left; rw [ho.neg_pow, one_pow, neg_neg]
    filter_upwards [Iio_mem_nhds h] with t ht
    have hneg : t < 0 := ht
    rw [sp, if_neg hneg.not_ge, neg_mul, ← mul_pow, neg_one_mul]
  · refine ⟨1,Or.inl rfl,?_⟩
    filter_upwards [Ioi_mem_nhds h] with t ht
    exact (sp_nonneg (le_of_lt (show 0 < t from ht))).trans (one_mul _).symm

theorem sp_local_dist {n : ℕ} (hn : 0 < n) (x : ℝ) :
    ∀ᶠ t in 𝓝 x, |sp n t - sp n x| = |t^n - x^n| := by
  by_cases hx : x = 0
  · subst x
    exact Eventually.of_forall (fun t => by rw [sp_zero hn,zero_pow hn.ne',sub_zero,
      sub_zero,sp_abs,abs_pow])
  obtain ⟨a,ha,h⟩ := sp_local hn hx
  filter_upwards [h] with t ht
  rw [ht,h.self_of_nhds,← mul_sub,abs_mul]
  rcases ha with rfl|rfl <;> simp

theorem sp_analytic_regular {n : ℕ} (hn : 0 < n) {x : ℝ} (hx : x ≠ 0) :
    AnalyticAt ℝ (sp n) x ∧ deriv (sp n) x ≠ 0 := by
  obtain ⟨a,ha,h⟩ := sp_local hn hx
  have h' : (fun t : ℝ => a*t^n) =ᶠ[𝓝 x] sp n := EventuallyEq.symm h
  refine ⟨(analyticAt_const.mul (analyticAt_id.pow n)).congr h',?_⟩
  have hd := ((hasDerivAt_pow n x).const_mul a).congr_of_eventuallyEq h'.symm
  rw [hd.deriv]
  have ha0 : a ≠ 0 := by rcases ha with rfl|rfl <;> norm_num
  have hn0 : (n : ℝ) ≠ 0 := by exact_mod_cast hn.ne'
  exact mul_ne_zero ha0 (mul_ne_zero hn0 (pow_ne_zero _ hx))

end PhaseScan

namespace PhaseScan
open Filter Topology Set Metric

/-- Locally an embedded analytic arc after a signed-power change of variable. -/
def Branch (f : ℝ → ℝ × ℝ) (x : ℝ) : Prop :=
  (∃ U ∈ 𝓝 x, InjOn f U) ∧
    ∃ n : ℕ, 0 < n ∧ AnalyticAt ℝ (fun t => f (x + sp n t)) 0

theorem sp_comp {p : ℕ} (hp : Odd p) {n : ℕ} (hn : 0 < n) (t : ℝ) :
    sp n (t^p) = sp (p*n) t := by
  rcases le_total 0 t with h|h
  · rw [sp_nonneg (pow_nonneg h p),sp_nonneg h,pow_mul]
  · have ht := neg_nonneg.mpr h
    have hu : 0 < p := hp.pos
    have he : sp n ((-t)^p) = sp (p*n) (-t) := by
      rw [sp_nonneg (pow_nonneg ht p),sp_nonneg ht,pow_mul]
    rw [hp.neg_pow, sp_neg hn, sp_neg (Nat.mul_pos hu hn)] at he
    exact neg_injective he

theorem small_sp {k : ℕ} (hk : 0 < k) : Tendsto (sp k) (𝓝 0) (𝓝 0) := by
  simpa only [sp_zero hk] using (sp_cont hk).tendsto 0

theorem small_inv {k : ℕ} (hk : 0 < k) :
    Tendsto (powerIso hk).symm (𝓝 0) (𝓝 0) := by
  have h : (powerIso hk).symm 0 = 0 := (powerIso hk).symm_apply_eq.mpr (sp_zero hk).symm
  simpa only [h] using (powerIso hk).symm.continuous.tendsto 0

private theorem no_mixed {f g : ℝ → ℝ × ℝ} {x a : ℝ}
    (ha : a = 1 ∨ a = -1) {n m p q : ℕ} (hm : 0 < m) (hq : 0 < q)
    (inj : ∃ U ∈ 𝓝 x, InjOn g U)
    (eq : ∀ᶠ t : ℝ in 𝓝 0, f (x + sp n (a*t^p)) = g (x + sp m (a*t^q)))
    (ep : Even p) (oq : Odd q) : False := by
  obtain ⟨U,hU,hgi⟩ := inj
  have hw : Tendsto (fun t : ℝ => x + sp m (a*t^q)) (𝓝 0) (𝓝 x) := by
    have hc : Continuous (fun t : ℝ => x + sp m (a*t^q)) :=
      continuous_const.add ((sp_cont hm).comp (continuous_const.mul (continuous_id.pow q)))
    simpa only [zero_pow hq.ne',mul_zero,sp_zero hm,add_zero] using hc.tendsto 0
  have hneg : Tendsto (fun t : ℝ => -t) (𝓝 0) (𝓝 0) := by simpa using continuous_neg.tendsto (0:ℝ)
  have hall := eq.and (hw.eventually (show ∀ᶠ z in 𝓝 x, z ∈ U from hU))
  have hboth : ∀ᶠ t in 𝓝[>] (0:ℝ), _ := (hall.and (hneg.eventually hall)).filter_mono nhdsWithin_le_nhds
  obtain ⟨t, ⟨⟨ht,hu⟩,⟨hmt,hmu⟩⟩,hp⟩ := (hboth.and self_mem_nhdsWithin).exists
  have he : x + sp m (a*t^q) = x + sp m (a*(-t)^q) := by
    apply hgi hu hmu
    rw [ep.neg_pow] at hmt
    exact ht.symm.trans hmt
  have he' := (sp_mono hm).injective (add_left_cancel he)
  rw [oq.neg_pow, mul_neg] at he'
  have h0 : a*t^q ≠ 0 := mul_ne_zero (by rcases ha with rfl|rfl <;> norm_num)
    (pow_ne_zero _ (ne_of_gt (show 0 < t from hp)))
  exact h0 (by linarith)

private theorem side_unique {f g : ℝ → ℝ × ℝ} {x a : ℝ} {n m p q : ℕ}
    (hf : Branch f x) (hg : Branch g x) (ha : a = 1 ∨ a = -1)
    (hn : 0 < n) (hm : 0 < m) (hp : 0 < p) (hq : 0 < q)
    (he : p*n = q*m) (hc : p.Coprime q)
    (af : AnalyticAt ℝ (fun t => f (x + sp n t)) 0)
    (ag : AnalyticAt ℝ (fun t => g (x + sp m t)) 0)
    (hs : ∃ᶠ u in 𝓝 x, 0 < a * (u-x) ∧ f u = g u) :
    f =ᶠ[𝓝 x] g := by
  let r := p*n
  have hr : 0 < r := Nat.mul_pos hp hn
  have ha2 : ∀ y : ℝ, a*(a*y)=y := by intro y; rcases ha with rfl|rfl <;> simp
  let inv := fun u : ℝ => (powerIso hr).symm (a * (u-x))
  have hi : Tendsto inv (𝓝 x) (𝓝 0) := by
    apply (small_inv hr).comp
    have contin : Continuous (fun u : ℝ => a * (u-x)) := continuous_const.mul (continuous_id.sub continuous_const)
    simpa only [sub_self,mul_zero] using contin.tendsto x
  have hi' (u : ℝ) : sp r (inv u) = a*(u-x) := (powerIso hr).apply_symm_apply _
  have back (u : ℝ) : x + a * sp r (inv u) = u := by rw [hi',ha2]; ring
  have af' : AnalyticAt ℝ (fun t : ℝ => f (x + sp n (a*t^p))) 0 := by
    have a0 : a*(0:ℝ)^p = 0 := by simp [hp.ne']
    exact (show AnalyticAt ℝ (fun t => f (x + sp n t)) (a*0^p) by rw [a0]; exact af).comp
      (f := fun t => a*t^p) (analyticAt_const.mul (analyticAt_id.pow p))
  have ag' : AnalyticAt ℝ (fun t : ℝ => g (x + sp m (a*t^q))) 0 := by
    have a0 : a*(0:ℝ)^q = 0 := by simp [hq.ne']
    exact (show AnalyticAt ℝ (fun t => g (x + sp m t)) (a*0^q) by rw [a0]; exact ag).comp
      (f := fun t => a*t^q) (analyticAt_const.mul (analyticAt_id.pow q))
  rcases af'.eventually_eq_or_eventually_ne ag' with eq | ne
  · have op : Odd p := Nat.not_even_iff_odd.mp fun ev =>
      no_mixed ha hm hq hg.1 eq ev (hc.coprime_dvd_left (even_iff_two_dvd.mp ev)).odd_of_left
    have oq : Odd q := Nat.not_even_iff_odd.mp fun ev =>
      no_mixed ha hn hp hf.1 (EventuallyEq.symm eq) ev
        (hc.symm.coprime_dvd_left (even_iff_two_dvd.mp ev)).odd_of_left
    filter_upwards [hi.eventually eq] with u hu
    change f (x + sp n (a*inv u^p)) = g (x + sp m (a*inv u^q)) at hu
    rw [sp_of_sign ha hn,sp_of_sign ha hm,sp_comp op hn,sp_comp oq hm,← he,back] at hu
    exact hu
  obtain ⟨u,⟨hpos,hu⟩, hnq⟩ := (hs.and_eventually (hi.eventually (eventually_nhdsWithin_iff.mp ne))).exists
  have ht : 0 < inv u := by
    apply (sp_mono hr).lt_iff_lt.mp
    rw [sp_zero hr,hi']
    exact hpos
  apply False.elim
  apply hnq ht.ne'
  have hb : x + a * (inv u)^(p*n) = u := by simpa only [r, sp_nonneg ht.le] using back u
  rw [sp_of_sign ha hn,sp_of_sign ha hm,sp_nonneg (pow_nonneg ht.le p),
    sp_nonneg (pow_nonneg ht.le q),← pow_mul,← pow_mul,← he,hb]
  exact hu

theorem branch_identity {f g : ℝ → ℝ × ℝ} {x : ℝ}
    (hf : Branch f x) (hg : Branch g x)
    (hs : ∃ᶠ u in 𝓝 x, u ≠ x ∧ f u = g u) : f =ᶠ[𝓝 x] g := by
  obtain ⟨n,hn,af⟩ := hf.2
  obtain ⟨m,hm,ag⟩ := hg.2
  let d := m.gcd n
  have hd : 0 < d := Nat.gcd_pos_of_pos_left n hm
  have dm : d ∣ m := Nat.gcd_dvd_left m n
  have dn : d ∣ n := Nat.gcd_dvd_right m n
  have hp := Nat.div_pos (Nat.le_of_dvd hm dm) hd
  have hq := Nat.div_pos (Nat.le_of_dvd hn dn) hd
  have he : m/d*n = n/d*m := by
    apply Nat.eq_of_mul_eq_mul_right hd
    rw [mul_right_comm, Nat.div_mul_cancel dm, mul_right_comm (n/d), Nat.div_mul_cancel dn, mul_comm]
  have orf : ∃ᶠ u in 𝓝 x, (0 < 1*(u-x) ∧ f u = g u) ∨ (0 < (-1)*(u-x) ∧ f u = g u) := by
    apply hs.mono
    rintro u ⟨hu,h⟩
    rcases lt_or_gt_of_ne hu with hlt|hlt
    · exact Or.inr ⟨by linarith,h⟩
    · exact Or.inl ⟨by linarith,h⟩
  rcases frequently_or_distrib.mp orf with h|h
  · exact side_unique hf hg (Or.inl rfl) hn hm hp hq he (Nat.coprime_div_gcd_div_gcd hd) af ag h
  · exact side_unique hf hg (Or.inr rfl) hn hm hp hq he (Nat.coprime_div_gcd_div_gcd hd) af ag h
end PhaseScan

namespace PhaseScan

open Filter Topology Set Metric

theorem Branch.congr {f g : ℝ → ℝ × ℝ} {x : ℝ} (hf : Branch f x)
    (he : f =ᶠ[𝓝 x] g) : Branch g x := by
  obtain ⟨⟨U,hU,inj⟩,n,hn,hf⟩ := hf
  constructor
  · refine ⟨U ∩ {t | f t = g t},inter_mem hU he,?_⟩
    intro a ha b hb hab
    exact inj ha.1 hb.1 ((show f a = g a from ha.2).trans (hab.trans (show f b = g b from hb.2).symm))
  · refine ⟨n,hn,hf.congr ?_⟩
    have h : Tendsto (fun t => x + sp n t) (𝓝 0) (𝓝 x) := by
      simpa only [add_zero] using (tendsto_const_nhds (x := x)).add (small_sp hn)
    exact he.comp_tendsto h

theorem branch_unique {I : Set ℝ} {f g : ℝ → ℝ × ℝ}
    (hf : ∀ t ∈ I, Branch f t) (hg : ∀ t ∈ I, Branch g t)
    (hI : IsPreconnected I) {t : ℝ} (ht : t ∈ I) (he : f =ᶠ[𝓝 t] g) :
    EqOn f g I := by
  let A := {u | f =ᶠ[𝓝 u] g}
  have ho : IsOpen A := isOpen_iff_mem_nhds.mpr fun _ hu => eventually_eventually_nhds.mpr hu
  have hsub : closure A ∩ I ⊆ A := by
    rintro u ⟨hu,hi⟩
    by_contra hne
    apply hne
    apply branch_identity (hf _ hi) (hg _ hi)
    apply (mem_closure_iff_frequently.mp hu).mono
    intro v hv
    exact ⟨fun h => hne (h ▸ hv), (show f =ᶠ[𝓝 v] g from hv).self_of_nhds⟩
  intro x hx
  have heq : f =ᶠ[𝓝 x] g :=
    hI.subset_of_closure_inter_subset ho ⟨t,ht,he⟩ hsub hx
  exact heq.self_of_nhds

variable {E : Type*} [TopologicalSpace E] {U : Set E} {X : E → ℝ} {Y : E → ℝ × ℝ}

/-- The same parameterized arc represents the two endpoint germs. -/
def LinkedArcs (X : E → ℝ) (Y : E → ℝ × ℝ) (p q : E) : Prop :=
  ∃ (I : Set ℝ) (f : ℝ → ℝ × ℝ), IsOpen I ∧ IsPreconnected I ∧ X p ∈ I ∧ X q ∈ I ∧
    (∀ t ∈ I, Branch f t) ∧ (∀ᶠ z in 𝓝 p, Y z = f (X z)) ∧ (∀ᶠ z in 𝓝 q, Y z = f (X z))

/-- Overlapping parameterized arcs patch on the entire intersection of two
intervals, even if a level of X is disconnected in the original domain. -/
theorem link_trans {p q r : E}
    (hop : ∃ᶠ z in 𝓝 q, X z ≠ X q) (hq : ContinuousAt X q) (hp : ContinuousAt X p) (hr : ContinuousAt X r)
    (h : LinkedArcs X Y p q) (k : LinkedArcs X Y q r) :
    LinkedArcs X Y p r := by
  classical
  obtain ⟨I, f, oi, ci, pi, qi, af, fp, fq⟩ := h
  obtain ⟨J, g, oj, cj, qj, rj, ag, gq, gr⟩ := k
  have he : f =ᶠ[𝓝 (X q)] g := by
    apply branch_identity (af _ qi) (ag _ qj)
    intro bad
    obtain ⟨z,hz,hy,hz',hg'⟩ := (hop.and_eventually
      ((hq.tendsto.eventually bad).and (fq.and gq))).exists
    exact hy ⟨hz,hz'.symm.trans hg'⟩
  have hIJ : IsPreconnected (I ∩ J) :=
    (ci.ordConnected.inter cj.ordConnected).isPreconnected
  have hfg : EqOn f g (I ∩ J) := branch_unique (fun s (h : s ∈ I ∩ J) => af s h.1)
    (fun s h => ag s h.2) hIJ (t := X q) ⟨qi, qj⟩ he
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

theorem chain_of_charts (hu : IsPreconnected U) (hc : ∀ x ∈ U, ContinuousAt X x)
    (hop : ∀ x ∈ U, ∃ᶠ z in 𝓝 x, X z ≠ X x)
    (charts : ∀ x ∈ U, ∃ f : ℝ → ℝ × ℝ, (∀ᶠ t in 𝓝 (X x), Branch f t) ∧ ∀ᶠ z in 𝓝 x, Y z = f (X z))
    {x y : E} (hx : x ∈ U) (hy : y ∈ U) : LinkedArcs X Y x y := by
  have near : ∀ p ∈ U, ∀ᶠ q in 𝓝[U] p, LinkedArcs X Y p q := by
    intro p hp
    obtain ⟨f, hf, hloc⟩ := charts p hp
    obtain ⟨ε,hε,ha⟩ := Metric.mem_nhds_iff.mp hf
    have hb := mem_ball_self (x := X p) hε
    apply eventually_nhdsWithin_of_eventually_nhds
    filter_upwards [eventually_eventually_nhds.mpr hloc, hc p hp (isOpen_ball.mem_nhds hb)]
      with q hq hbq
    exact ⟨ball (X p) ε, f, isOpen_ball, (convex_ball _ _).isPreconnected, hb, hbq,
      fun _ ht => ha ht, hloc, hq⟩
  have trans : ∀ p q r, p ∈ U → q ∈ U → r ∈ U → LinkedArcs X Y p q →
      LinkedArcs X Y q r → LinkedArcs X Y p r :=
    fun p q r hp hq hr => link_trans (hop q hq) (hc q hq) (hc p hp) (hc r hr)
  have symm : ∀ p q, p ∈ U → q ∈ U → LinkedArcs X Y p q → LinkedArcs X Y q p := by
    rintro p q _ _ ⟨I, f, oi, ci, pi, qi, af, fp, fq⟩
    exact ⟨I, f, oi, ci, qi, pi, af, fq, fp⟩
  exact hu.induction₂ (LinkedArcs X Y) near trans symm hx hy

theorem join_arcs (hu : IsPreconnected U) (hc : ∀ x ∈ U, ContinuousAt X x)
    (hop : ∀ x ∈ U, ∃ᶠ z in 𝓝 x, X z ≠ X x)
    (charts : ∀ x ∈ U, ∃ f : ℝ → ℝ × ℝ, (∀ᶠ t in 𝓝 (X x), Branch f t) ∧ ∀ᶠ z in 𝓝 x, Y z = f (X z))
    {x y : E} (hx : x ∈ U) (hy : y ∈ U) (he : X x = X y) : Y x = Y y := by
  obtain ⟨_, f, _, _, _, _, _, hfx, hfy⟩ := chain_of_charts hu hc hop charts hx hy
  exact hfx.self_of_nhds.trans ((congrArg f he).trans hfy.self_of_nhds.symm)
end PhaseScan

namespace PhaseScan
open Set Filter Metric Topology

/-- The signed-power description holds at nearby points too. Away from
the center the inverse parameter is analytic with nonzero derivative. -/
theorem nearby_branch {f : ℝ → ℝ × ℝ} {x : ℝ} (h : Branch f x) :
    ∀ᶠ y in 𝓝 x, Branch f y := by
  obtain ⟨U, hU, hi⟩ := h.1
  obtain ⟨n,hn,ha⟩ := h.2
  have ht : Tendsto (fun y => (powerIso hn).symm (y-x)) (𝓝 x) (𝓝 0) := by
    apply (small_inv hn).comp
    have contin : Continuous (fun u : ℝ => u-x) := continuous_id.sub continuous_const
    simpa only [sub_self] using contin.tendsto x
  filter_upwards [eventually_eventually_nhds.mpr hU, ht.eventually ha.eventually_analyticAt]
    with y hy hay
  by_cases he : y = x
  · exact he.symm ▸ h
  refine ⟨⟨U,hy,hi⟩,1,by decide,?_⟩
  let t := (powerIso hn).symm (y-x)
  have hty : sp n t = y-x := (powerIso hn).apply_symm_apply _
  have ht0 : t ≠ 0 := by
    intro hzero
    rw [hzero,sp_zero hn] at hty
    exact he (sub_eq_zero.mp hty.symm)
  obtain ⟨hp,hp'⟩ := sp_analytic_regular hn ht0
  have hder : deriv (fun z => x + sp n z) t ≠ 0 := by
    rw [(hp.differentiableAt.hasDerivAt.const_add x).deriv]
    exact hp'
  have hf : AnalyticAt ℝ f (x + sp n t) :=
    (analyticAt_comp_iff_of_deriv_ne_zero (g := f) (f := fun z => x + sp n z)
      (analyticAt_const.add hp) hder).mp hay
  rw [hty, show x + (y-x) = y by ring] at hf
  simp only [sp_one]
  have hf' : AnalyticAt ℝ f (y + (0:ℝ)) := by simpa using hf
  exact hf'.comp (f := fun z => y+z) (analyticAt_const.add analyticAt_id)

/-- A parametrized branch admits continuous inversion of the signed
power at the center. Its real parameter need not be differentiable there. -/
theorem Branch.continuousAt {f : ℝ → ℝ × ℝ} {x : ℝ} (h : Branch f x) :
    ContinuousAt f x := by
  obtain ⟨n,hn,ha⟩ := h.2
  have hi : Tendsto (fun u => (powerIso hn).symm (u-x)) (𝓝 x) (𝓝 0) := by
    apply (small_inv hn).comp
    have c : Continuous (fun u : ℝ => u-x) := continuous_id.sub continuous_const
    simpa only [sub_self] using c.tendsto x
  have hc := ha.continuousAt.tendsto.comp hi
  have eq (u : ℝ) : sp n ((powerIso hn).symm (u-x)) = u-x := (powerIso hn).apply_symm_apply _
  have ea (u : ℝ) : x + (u-x) = u := by ring
  simpa only [ContinuousAt, Function.comp_def, eq, sp_zero hn, add_zero, ea] using hc

/-- The outer map agrees with one two-sided embedded branch near every
attained parameter, including a possible endpoint of the parameter range. -/
def Traces {E : Type*} (g : E → ℝ) (F : E → ℝ × ℝ) : Prop :=
  ∃ Q : ℝ → ℝ × ℝ, (∀ x, F x = Q (g x)) ∧ ContinuousOn Q (range g) ∧
    ∀ p, ∃ f : ℝ → ℝ × ℝ, Branch f (g p) ∧ Q =ᶠ[𝓝[range g] (g p)] f

theorem trace_of_charts {E : Type*} [TopologicalSpace E] {g : E → ℝ} {F : E → ℝ × ℝ}
    (hu : IsPreconnected (univ : Set E)) (hc : Continuous g)
    (hop : ∀ x, ∃ᶠ z in 𝓝 x, g z ≠ g x)
    (charts : ∀ x, ∃ f : ℝ → ℝ × ℝ, (∀ᶠ t in 𝓝 (g x), Branch f t) ∧
      ∀ᶠ z in 𝓝 x, F z = f (g z)) : Traces g F := by
  classical
  let Q := fun t : ℝ => if h : t ∈ range g then F (Classical.choose h) else 0
  have chain (x y : E) : LinkedArcs g F x y :=
    chain_of_charts (X:=g) (Y:=F) hu (fun _ _ => hc.continuousAt)
      (fun p _ => hop p) (fun p _ => charts p) (mem_univ x) (mem_univ y)
  have he (x : E) : F x = Q (g x) := by
    have hm : g x ∈ range g := mem_range_self x
    unfold Q
    rw [dif_pos hm]
    obtain ⟨_,f,_,_,_,_,_,hx,hy⟩ := chain x (Classical.choose hm)
    exact hx.self_of_nhds.trans ((congrArg f (Classical.choose_spec hm).symm).trans
      hy.self_of_nhds.symm)
  have near (p : E) : ∃ f : ℝ → ℝ × ℝ, Branch f (g p) ∧ Q =ᶠ[𝓝[range g] (g p)] f := by
    obtain ⟨f,hf,ho⟩ := charts p
    obtain ⟨r,hr,hb⟩ := Metric.mem_nhds_iff.mp hf
    have hp := mem_ball_self (x := g p) hr
    refine ⟨f,hf.self_of_nhds,?_⟩
    filter_upwards [self_mem_nhdsWithin,mem_nhdsWithin_of_mem_nhds
      (ball_mem_nhds (g p) hr)] with t ht ht'
    obtain ⟨y,rfl⟩ := (show t ∈ range g from ht)
    obtain ⟨I,v,_,ci,pi,yi,hv,vp,vy⟩ := chain p y
    have ev : v =ᶠ[𝓝 (g p)] f := by
      apply branch_identity (hv _ pi) hf.self_of_nhds
      intro bad
      obtain ⟨u,hu,hn,hu',hvu⟩ := ((hop p).and_eventually
        (((hc.tendsto p).eventually bad).and (vp.and ho))).exists
      exact hn ⟨hu,hu'.symm.trans hvu⟩
    have cc : IsPreconnected (I ∩ ball (g p) r) :=
      (ci.ordConnected.inter (convex_ball _ _).isPreconnected.ordConnected).isPreconnected
    have eq : EqOn v f (I ∩ ball (g p) r) := branch_unique
      (fun u h => hv u h.1) (fun _ h => hb h.2) cc (t:=g p) ⟨pi,hp⟩ ev
    exact (he y).symm.trans (vy.self_of_nhds.trans (eq ⟨yi,ht'⟩))
  refine ⟨Q,he,?_,near⟩
  rintro _ ⟨p,rfl⟩
  obtain ⟨f,hf,hq⟩ := near p
  exact hf.continuousAt.continuousWithinAt.congr_of_eventuallyEq hq
    (hq.eq_of_nhdsWithin (mem_range_self p))

/-- A local embedded chart on a metric ball. -/
structure Window {E : Type*} [MetricSpace E]
    (F : E → ℝ × ℝ) (p : E) where
  U : Set E
  op : IsOpen U
  mem : p ∈ U
  cv : ∃ r : ℝ, U = ball p r
  d : E → ℝ
  co : ContinuousOn d U
  sep : ∀ x∈U, ∀ y∈U, d x = d y ↔ F x = F y
  ds : ∀ x∈U, ∀ᶠ y in 𝓝 x, |d y - d x| = |(F y).1 - (F x).1|
  arc : ∀ a c : ℝ, (a = 1 ∨ a = -1) →
    ∃ f : ℝ → ℝ × ℝ, Branch f (a * d p + c) ∧ ∀ x∈U, F x = f (a*d x+c)

variable {E : Type*} [MetricSpace E]
variable {F : E → ℝ × ℝ} {p : E}

theorem make_window {b : ℝ → ℝ} {a R r : ℝ} {q : ℕ}
    (hb : AnalyticOnNhd ℝ b (Ioo (-r) r)) (hq : 0 < q)
    (ha : a = 1 ∨ a = -1) {s : E → ℝ} (hR : 0 < R) (hrr : R < r)
    (hinj : InjOn (fun t:ℝ => ((F p).1+a*t^q,b t)) (Ioo (-R) R))
    (hs : ∀ᶠ x in 𝓝 p, ContinuousAt s x ∧ s x ∈ Ioo (-R) R ∧
      F x = ((F p).1+a*(s x)^q,b (s x))) :
    Nonempty (Window F p) := by
  let A : ℝ → ℝ × ℝ := fun t => ((F p).1+a*t^q,b t)
  have hr : 0 < r := hR.trans hrr
  have a0 : a ≠ 0 := by rcases ha with rfl | rfl <;> norm_num
  have hsp : s p = 0 := by
    have hx : (F p).1 = (F p).1 + a * (s p)^q := congrArg Prod.fst hs.self_of_nhds.2.2
    have hzero : a * (s p)^q = 0 := by linarith
    exact Classical.byContradiction fun h => (mul_ne_zero a0 (pow_ne_zero _ h)) hzero
  have ha' : AnalyticAt ℝ A 0 := by
    have hv : AnalyticAt ℝ (fun t : ℝ => (F p).1 + a*t^q) 0 :=
      analyticAt_const.add (analyticAt_const.mul (analyticAt_id.pow q))
    have hw := hb 0 ⟨neg_lt_zero.mpr hr,hr⟩
    have hh := (((ContinuousLinearMap.inl ℝ ℝ ℝ).analyticAt _).comp hv).add
      (((ContinuousLinearMap.inr ℝ ℝ ℝ).analyticAt _).comp hw)
    convert hh using 1
    ext u <;> simp [A]
  obtain ⟨ε,hε,hu⟩ := Metric.mem_nhds_iff.mp hs
  let U := ball p ε
  let d := fun x => sp q (s x)
  have emb : ∀ x ∈ U, F x = A (s x) := fun _ hx => (hu hx).2.2
  have ctl : ∀ x ∈ U, ContinuousAt s x := fun _ hx => (hu hx).1
  refine ⟨⟨U,isOpen_ball,mem_ball_self hε,⟨ε,rfl⟩,d,?_,?_,?_,?_⟩⟩
  · exact fun x hx => ((sp_cont hq).continuousAt.comp (ctl x hx)).continuousWithinAt
  · intro x hx y hy
    constructor
    · intro e
      rw [emb x hx,emb y hy,(sp_mono hq).injective e]
    · intro e
      rw [emb x hx,emb y hy] at e
      exact congrArg (sp q) (hinj (hu hx).2.1 (hu hy).2.1 e)
  · intro x hx
    have near : U ∈ 𝓝 x := isOpen_ball.mem_nhds hx
    filter_upwards [near,(ctl x hx).tendsto.eventually (sp_local_dist hq (s x))] with y hy h
    change |sp q (s y) - sp q (s x)| = |(F y).1 - (F x).1|
    have xx : (F x).1 = (F p).1 + a*(s x)^q := congrArg Prod.fst (emb x hx)
    have yy : (F y).1 = (F p).1 + a*(s y)^q := congrArg Prod.fst (emb y hy)
    rw [xx,yy,add_sub_add_left_eq_sub,← mul_sub,abs_mul,h]
    have habs : |a| = 1 := by rcases ha with rfl | rfl <;> simp
    rw [habs,one_mul]
  · intro i c hsign
    let u : ℝ → ℝ := fun z => (powerIso hq).symm (i*(z-c))
    have uinverse (t : ℝ) : u (i * sp q t + c) = t := by
      have hc : i * (i * sp q t) = sp q t := by rcases hsign with rfl | rfl <;> simp
      unfold u
      rw [add_sub_cancel_right,hc]
      exact (powerIso hq).symm_apply_apply _
    have hmid : i * d p + c = c := by simp [d,hsp,sp_zero hq]
    have uc : Continuous u := (powerIso hq).symm.continuous.comp
      (continuous_const.mul (continuous_id.sub continuous_const))
    have uz : u c = 0 := by simpa [sp_zero hq] using uinverse 0
    refine ⟨A ∘ u,?_,?_⟩
    · rw [hmid]
      constructor
      · have un : u ⁻¹' Ioo (-R) R ∈ 𝓝 c := uc.continuousAt.preimage_mem_nhds
          (isOpen_Ioo.mem_nhds (by rw [uz]; exact ⟨neg_lt_zero.mpr hR,hR⟩))
        refine ⟨_,un,?_⟩
        intro x hx y hy hxy
        have he : i*(x-c) = i*(y-c) :=
          (powerIso hq).symm.injective (hinj hx hy hxy)
        have hi : i ≠ 0 := by rcases hsign with rfl | rfl <;> norm_num
        have hxy' := mul_left_cancel₀ hi he
        linarith
      · refine ⟨q,hq,?_⟩
        have he (t : ℝ) : u (c + sp q t) = i * t := by
          unfold u
          rw [add_sub_cancel_left,← sp_of_sign hsign hq]
          exact (powerIso hq).symm_apply_apply _
        simp only [Function.comp_apply,he]
        have har : AnalyticAt ℝ A (i * 0) := by simpa using ha'
        exact har.comp (f := fun t => i*t) (analyticAt_const.mul analyticAt_id)
    · intro x hx
      change F x = A (u (i * sp q (s x) + c))
      rw [uinverse,emb x hx]

theorem relative_factor {E : Type*} [MetricSpace E] {F : E → ℝ × ℝ}
    (co : Continuous F) (hconn : IsPreconnected (univ : Set E))
    (ballpair : ∀ p : E, ∀ r : ℝ, ∀ q : E, ∀ s : ℝ, IsPreconnected (ball p r ∩ ball q s))
    (contract : (∃ x y, (F x).1 ≠ (F y).1) → ∃ (o : E) (H : C(unitInterval × E, E)),
      (∀ x, H (0,x) = o) ∧ (∀ x, H (1,x) = x))
    (vary : (∃ x y, (F x).1 ≠ (F y).1) → ∀ x, ¬ F =ᶠ[𝓝 x] (fun _ => F x))
    (arcs : (∃ x y, (F x).1 ≠ (F y).1) → ∀ p : E,
      ∃ (b : ℝ → ℝ) (a r : ℝ) (q : ℕ),
      AnalyticOnNhd ℝ b (Ioo (-r) r) ∧ 0 < r ∧ 0 < q ∧ (a = 1 ∨ a = -1) ∧
      (Even q → ¬ ∀ᶠ t in 𝓝 (0 : ℝ), b t = b (-t)) ∧
      ∀ᶠ z in 𝓝 p, OnArc b a q r ((F z).1 - (F p).1) (F z).2) :
    ∃ g : E → ℝ, Continuous g ∧ Traces g F ∧
      ((∃ x y, (F x).1 ≠ (F y).1) → ∀ x,
        ∀ᶠ y in 𝓝 x, |g y - g x| = |(F y).1 - (F x).1|) := by
  by_cases hne : ∃ x y, (F x).1 ≠ (F y).1
  · obtain ⟨o,H,hstart,hend⟩ := contract hne
    have windows (p : E) : Nonempty (Window F p) := by
      obtain ⟨b,a,r,q,hb,hr,hq,ha,hred,hon⟩ := arcs hne p
      obtain ⟨s,R,hR,hrr,hinj,hs⟩ := embedded_param co hb hr hq ha hred hon
      exact make_window (p:=p) (F:=F) (s:=s) hb hq ha hR hrr hinj hs
    let W := fun p => Classical.choice (windows p)
    have var : ∀ p x, x ∈ (W p).U → ∀ c : ℝ, ¬ (∀ᶠ y in 𝓝 x, (W p).d y = c) := by
      intro p x hx c hc
      have he : F =ᶠ[𝓝 x] (fun _ => F x) := by
        filter_upwards [hc,(W p).op.eventually_mem hx] with y hy hy'
        exact ((W p).sep y hy' x hx).mp (hy.trans hc.self_of_nhds.symm)
      exact vary hne x he
    obtain ⟨g,hg,hform⟩ := develop_relative F (fun p => (W p).U) (fun p => (W p).d)
      (fun p => (W p).op) (fun p => (W p).mem) (fun p q => by
        obtain ⟨r,hr⟩ := (W p).cv
        obtain ⟨s,hs⟩ := (W q).cv
        rw [hr,hs]
        exact ballpair p r q s)
      (fun p r => by simpa using ballpair p r p r) o H hstart hend
      (fun p => (W p).co) (fun p => (W p).sep) (fun p => (W p).ds) var
    have varies (p : E) : ∃ᶠ z in 𝓝 p, g z ≠ g p := by
      intro h
      have he : ∀ᶠ z in 𝓝 p, g z = g p := by simpa only [not_ne_iff] using h
      obtain ⟨a,c,ha,formula⟩ := hform p
      have ha0 : a ≠ 0 := by rcases ha with rfl | rfl <;> norm_num
      apply var p p (W p).mem ((W p).d p)
      filter_upwards [he,(W p).op.eventually_mem (W p).mem] with z hgz hz
      exact mul_left_cancel₀ ha0 (add_right_cancel
        ((formula z hz).symm.trans (hgz.trans (formula p (W p).mem))))
    have charts (p : E) : ∃ f : ℝ → ℝ × ℝ,
        (∀ᶠ t in 𝓝 (g p), Branch f t) ∧ ∀ᶠ z in 𝓝 p, F z = f (g z) := by
      obtain ⟨a,c,ha,formula⟩ := hform p
      obtain ⟨f,hf,hobs⟩ := (W p).arc a c ha
      refine ⟨f, ?_, ?_⟩
      · rw [formula p (W p).mem]
        exact nearby_branch hf
      · filter_upwards [(W p).op.eventually_mem (W p).mem] with z hz
        rw [formula z hz]
        exact hobs z hz
    refine ⟨g,hg,trace_of_charts hconn hg varies charts,?_⟩
    intro _ p
    obtain ⟨a,c,ha,h⟩ := hform p
    filter_upwards [(W p).op.eventually_mem (W p).mem,(W p).ds p (W p).mem] with y hy he
    rw [h y hy,h p (W p).mem,add_sub_add_right_eq_sub,← mul_sub,abs_mul,he]
    rcases ha with rfl|rfl <;> simp
  · obtain ⟨c,hc⟩ : ∃ c : ℝ, ∀ p, (F p).1 = c := by
      by_cases hE : Nonempty E
      · obtain ⟨x⟩ := hE
        exact ⟨(F x).1, fun y => Classical.byContradiction (fun h => hne ⟨y,x,h⟩)⟩
      · exact ⟨0, fun p => (hE ⟨p⟩).elim⟩
    let f := fun t : ℝ => (c,t)
    refine ⟨fun p => (F p).2,co.snd,⟨f,fun x => Prod.ext (hc x) rfl,
      (continuous_const.prodMk continuous_id).continuousOn,?_⟩,fun h => (hne h).elim⟩
    intro p
    refine ⟨f, ⟨⟨univ,univ_mem,fun a _ b _ h => congrArg Prod.snd h⟩,1,by decide,?_⟩,
      EventuallyEq.rfl⟩
    simp only [sp_one]
    have hv : AnalyticAt ℝ (fun t : ℝ => (F p).2 + t) 0 := analyticAt_const.add analyticAt_id
    have hw := (((ContinuousLinearMap.inl ℝ ℝ ℝ).analyticAt _).comp
      (show AnalyticAt ℝ (fun _ : ℝ => c) 0 from analyticAt_const)).add
      (((ContinuousLinearMap.inr ℝ ℝ ℝ).analyticAt _).comp hv)
    convert hw using 1
    ext u <;> simp [f]

end PhaseScan

namespace PhaseScan
open Filter Set Topology

variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] [CompleteSpace E]
    {F : E → ℝ × ℝ} {B : Set E}

/-- A globally analytic planar map with a thin image on a set with interior
has a continuous real coordinate distinguishing all distinct observations. -/
theorem singular_factor (hF : AnalyticOnNhd ℝ F univ)
    (hi : (interior B).Nonempty) (ht : interior (F '' B) = ∅) :
    ∃ g : E → ℝ, Continuous g ∧ Traces g F ∧
      ((∃ x y, (F x).1 ≠ (F y).1) → ∀ x,
        ∀ᶠ y in 𝓝 x, |g y - g x| = |(F y).1 - (F x).1|) := by
  have co : Continuous F := continuous_iff_continuousAt.mpr fun x => (hF x (mem_univ x)).continuousAt
  apply relative_factor co isPreconnected_univ
    (fun p r q s => ((convex_ball p r).inter (convex_ball q s)).isPreconnected)
    _ _ (local_arc hF hi ht)
  · intro _
    let H : C(unitInterval × E, E) :=
      ⟨fun u => (u.1 : ℝ) • u.2, (continuous_subtype_val.comp continuous_fst).smul continuous_snd⟩
    exact ⟨0,H,fun x => zero_smul ℝ x,fun x => one_smul ℝ x⟩
  · intro hne x he
    have eq : EqOn F (fun _ => F x) univ := hF.eqOn_of_preconnected_of_eventuallyEq
      (fun _ _ => analyticAt_const) isPreconnected_univ (mem_univ x) he
    obtain ⟨u,v,huv⟩ := hne
    exact huv (congrArg Prod.fst ((eq (mem_univ u)).trans (eq (mem_univ v)).symm))

theorem singular_lift (hF : AnalyticOnNhd ℝ F univ)
    (hi : (interior B).Nonempty) (ht : interior (F '' B) = ∅) :
    ∃ g : E → ℝ, Continuous g ∧ ∀ x y, g x = g y → F x = F y := by
  obtain ⟨g,hg,⟨Q,hQ,_,_⟩,_⟩ := singular_factor hF hi ht
  exact ⟨g,hg,fun x y e => (hQ x).trans ((congrArg Q e).trans (hQ y).symm)⟩

theorem singular_coordinate (hF : AnalyticOnNhd ℝ F univ)
    (hi : (interior B).Nonempty) (ht : interior (F '' B) = ∅) :
    CurveCoordinate F := Or.inl (singular_lift hF hi ht)

/-- No regularity or choice of normalization at singular points is assumed. -/
theorem singular_compression (hF : AnalyticOnNhd ℝ F univ)
    (hi : (interior B).Nonempty) (ht : interior (F '' B) = ∅)
    (hc : IsCompact B) (hB : Convex ℝ B) :
    ∃ x ∈ B, ∃ y ∈ B, segment ℝ x y ⊆ B ∧ F '' segment ℝ x y = F '' B :=
  compact_compression (singular_coordinate hF hi ht) hB hc (hi.mono interior_subset)

/-- In a closed strip the segment length is bounded by twice any radius
giving a representative of each observation in the strip. -/
theorem singular_radius_compression [ProperSpace E] (hF : AnalyticOnNhd ℝ F univ)
    (hi : (interior B).Nonempty) (ht : interior (F '' B) = ∅)
    (hB : Convex ℝ B) (closed : IsClosed B) (o : E) (R : ℝ)
    (rep : ∀ x ∈ B, ∃ y ∈ B, dist y o ≤ R ∧ F y = F x) :
    ∃ x ∈ B, ∃ y ∈ B, segment ℝ x y ⊆ B ∧ F '' segment ℝ x y = F '' B ∧
      ‖y - x‖ ≤ 2 * R :=
  radius_compression (singular_coordinate hF hi ht) hB closed (hi.mono interior_subset) o R rep

end PhaseScan

#print axioms PhaseScan.power_chart
#print axioms PhaseScan.reduced_arc
#print axioms PhaseScan.propagate_segment
#print axioms PhaseScan.propagate
#print axioms PhaseScan.regular_on_punctured_line
#print axioms PhaseScan.line_arc
#print axioms PhaseScan.local_arc
#print axioms PhaseScan.embedded_param
#print axioms PhaseScan.glue_relative
#print axioms PhaseScan.develop_relative
#print axioms PhaseScan.glue_coordinates
#print axioms PhaseScan.develop_coordinates
#print axioms PhaseScan.sp_nonneg
#print axioms PhaseScan.sp_zero
#print axioms PhaseScan.sp_neg
#print axioms PhaseScan.sp_abs
#print axioms PhaseScan.sp_mono
#print axioms PhaseScan.sp_surj
#print axioms PhaseScan.sp_cont
#print axioms PhaseScan.sp_one
#print axioms PhaseScan.sp_of_sign
#print axioms PhaseScan.sp_local
#print axioms PhaseScan.sp_local_dist
#print axioms PhaseScan.sp_analytic_regular
#print axioms PhaseScan.sp_comp
#print axioms PhaseScan.small_sp
#print axioms PhaseScan.small_inv
#print axioms PhaseScan.branch_identity
#print axioms PhaseScan.Branch.congr
#print axioms PhaseScan.branch_unique
#print axioms PhaseScan.link_trans
#print axioms PhaseScan.chain_of_charts
#print axioms PhaseScan.join_arcs
#print axioms PhaseScan.nearby_branch
#print axioms PhaseScan.Branch.continuousAt
#print axioms PhaseScan.trace_of_charts
#print axioms PhaseScan.make_window
#print axioms PhaseScan.relative_factor
#print axioms PhaseScan.singular_factor
#print axioms PhaseScan.singular_lift
#print axioms PhaseScan.singular_coordinate
#print axioms PhaseScan.singular_compression
#print axioms PhaseScan.singular_radius_compression
