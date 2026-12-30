import SharpExamples

/-!
Sharpness for a Lipschitz bound on the full three-torus. The map
is an analytic perturbation in the third ambient coordinate. Its
restriction to the slanted cylinder varies quadratically in the slope.
-/

namespace PhaseScan
open Real Set Filter Topology
noncomputable section

def ambPhase (β z : ℝ) := β / (2*π) * Real.sin (2*π*z)
def ambScreen (β : ℝ) (x : ℝ × ℝ × ℝ) := turnSpot (x.1 + ambPhase β x.2.2)
def ambLift (β : ℝ) (p : ℝ × ℝ) := p.1 + ambPhase β (β*p.2)
def ambSpot (β : ℝ) (p : ℝ × ℝ) := turnSpot (ambLift β p)

def ambLengths (h β : ℝ) : Set ℝ := {l | ∃ p ∈ cylStrip h, ∃ q ∈ cylStrip h,
  ambSpot β '' segment ℝ p q = ambSpot β '' cylStrip h ∧ l = cylDist p q}

def ambRatio (h β : ℝ) : ℝ :=
  let L := sInf (ambLengths h β)
  dist (ambSpot β (0,0)) (ambSpot β (0,h)) / (cylLip β * cylDiameter h * (√(1-L^2)/L))

theorem amb_restriction (β : ℝ) (p : ℝ × ℝ) : ambScreen β (cylEmbed β p) = ambSpot β p :=
  rfl

theorem amb_analytic (β : ℝ) : AnalyticOnNhd ℝ (ambScreen β) univ := by
  intro p _
  have hz : AnalyticAt ℝ (fun x : ℝ × ℝ × ℝ => x.2.2) p :=
    ((ContinuousLinearMap.snd ℝ ℝ ℝ).analyticAt _).comp
      ((ContinuousLinearMap.snd ℝ ℝ (ℝ × ℝ)).analyticAt p)
  have hf : AnalyticAt ℝ (fun x : ℝ × ℝ × ℝ => 2*π*x.2.2) p :=
    analyticAt_const.mul hz
  have ha : AnalyticAt ℝ (fun x : ℝ × ℝ × ℝ => x.1+ambPhase β x.2.2) p :=
    ((ContinuousLinearMap.fst ℝ ℝ (ℝ × ℝ)).analyticAt p).add
      (analyticAt_const.mul (Real.analyticAt_sin.comp hf))
  exact (turnSpot_analytic _ (mem_univ _)).comp ha

theorem amb_thin (β : ℝ) (S : Set (ℝ × ℝ × ℝ)) :
    interior (ambScreen β '' S) = ∅ := by
  have hs : ambScreen β '' S ⊆ Metric.sphere (0:ℂ) 1 := by
    rintro _ ⟨p,_,rfl⟩
    rw [Metric.mem_sphere,dist_zero_right]
    exact turnSpot_unit _
  exact Set.eq_empty_of_subset_empty
    ((interior_mono hs).trans_eq (interior_sphere (0:ℂ) one_ne_zero))

theorem amb_period (β x y z : ℝ) (i j k : ℤ) :
    ambScreen β (x+i,y+j,z+k) = ambScreen β (x,y,z) := by
  change turnSpot (x+i+ambPhase β (z+k)) = turnSpot (x+ambPhase β z)
  unfold ambPhase
  rw [show 2*π*(z+k) = 2*π*z+k*(2*π) by ring,Real.sin_add_int_mul_two_pi,
    add_right_comm,turnSpot_period]

private theorem amb_dev {β : ℝ} (hb : 0 < β) (x y : ℝ) :
    |ambPhase β y - ambPhase β x| ≤ β * |y-x| := by
  unfold ambPhase
  rw [← mul_sub,abs_mul, abs_of_pos (by positivity : 0 < β/(2*π))]
  refine (mul_le_mul_of_nonneg_left (Real.abs_sin_sub_sin_le _ _) (by positivity : 0 ≤ β/(2*π))).trans ?_
  rw [← mul_sub,abs_mul,abs_of_pos (by positivity : 0 < 2*π)]
  exact le_of_eq (by field_simp)

private theorem amb_gain_aux {b x y z : ℝ} (hy : |y| ≤ b*|z|) :
    |x+y| ≤ √(1+b^2) * √(x^2+z^2) := by
  refine (abs_add_le _ _).trans ((add_le_add_right hy _).trans ?_)
  have hp : 0 ≤ b*|z| := (abs_nonneg _).trans hy
  rw [← sq_le_sq₀ (add_nonneg (abs_nonneg _) hp) (by positivity),
    mul_pow,Real.sq_sqrt (by positivity),Real.sq_sqrt (by positivity)]
  have E : (|x|+b*|z|)^2 + (|z|-b*|x|)^2 = (1+b^2)*(x^2+z^2) := by
    rw [← sq_abs x, ← sq_abs z]
    ring
  exact (le_add_of_nonneg_right (sq_nonneg _)).trans_eq E

theorem amb_lipschitz {β : ℝ} (hb : 0 < β) (u v w x y z : ℝ) :
    dist (ambScreen β (u,v,w)) (ambScreen β (x,y,z)) ≤
      cylLip β * √((u-x)^2+(v-y)^2+(w-z)^2) := by
  change dist (turnSpot (u+ambPhase β w)) (turnSpot (x+ambPhase β z)) ≤ _
  rw [turnSpot_dist,add_sub_add_comm]
  refine (mul_le_mul_of_nonneg_left Real.abs_sin_le_abs (by norm_num : (0:ℝ) ≤ 2)).trans ?_
  rw [abs_mul,abs_of_pos Real.pi_pos,← mul_assoc,cylLip,mul_assoc (2*π)]
  refine mul_le_mul_of_nonneg_left ((amb_gain_aux (amb_dev hb z w)).trans ?_) (by positivity)
  exact mul_le_mul_of_nonneg_left (Real.sqrt_le_sqrt (by linarith [sq_nonneg (v-y)])) (by positivity)

private theorem amb_gain {β : ℝ} (hb : 0 < β) (p q : ℝ × ℝ) :
    |ambLift β q - ambLift β p| ≤ √(1+(β^2)^2) * cylDist p q := by
  have hm := amb_dev hb (β*p.2) (β*q.2)
  rw [← mul_sub β q.2 p.2,abs_mul,abs_of_pos hb,← mul_assoc,← sq] at hm
  rw [ambLift,ambLift,add_sub_add_comm]
  exact amb_gain_aux hm

private theorem amb_lower_aux {β h : ℝ} (hb : 0 < β) :
    ∀ l ∈ ambLengths h β, cylLength (β^2) ≤ l := by
  rintro _ ⟨p,hp,q,_,full,rfl⟩
  by_contra! hshort
  rw [cylLength,lt_div_iff₀ (by positivity), mul_comm] at hshort
  let m : ℝ × ℝ := ((p.1+q.1)/2,(p.2+q.2)/2)
  let a := ambLift β m + 1/2
  have ha : turnSpot a ∈ ambSpot β '' segment ℝ p q := by
    rw [full]
    refine ⟨(a-ambPhase β (β*p.2),p.2),hp,?_⟩
    change turnSpot (a-ambPhase β (β*p.2) + ambPhase β (β*p.2)) = turnSpot a
    rw [sub_add_cancel]
  rw [segment_eq_image] at ha
  obtain ⟨_,⟨t,ht,rfl⟩,he⟩ := ha
  let z := (1-t) • p + t • q
  have hhalf : cylDist m z ≤ 1/2 * cylDist p q := by
    have hh : |t-1/2| ≤ 1/2 := abs_le.mpr ⟨by linarith [ht.1],by linarith [ht.2]⟩
    have hdist : cylDist m z = |t-1/2| * cylDist p q := by
      unfold cylDist
      rw [← Real.sqrt_sq_eq_abs, ← Real.sqrt_mul (sq_nonneg _)]
      simp only [z,m,Prod.fst_add,Prod.snd_add,Prod.smul_fst,Prod.smul_snd,smul_eq_mul]
      congr 1
      ring
    rw [hdist]
    exact mul_le_mul_of_nonneg_right hh (Real.sqrt_nonneg _)
  have hu : |ambLift β z - ambLift β m| < 1/2 := by
    refine (amb_gain hb m z).trans_lt ?_
    refine (mul_le_mul_of_nonneg_left hhalf (by positivity)).trans_lt ?_
    linarith
  obtain ⟨s1,s2⟩ := abs_lt.mp hu
  have hz : a - ambLift β z ∈ Ioo (0:ℝ) 1 := by unfold a; constructor <;> linarith
  have hs := Real.sin_pos_of_pos_of_lt_pi (mul_pos Real.pi_pos hz.1)
    (by simpa using mul_lt_mul_of_pos_left hz.2 Real.pi_pos)
  have hdist := turnSpot_dist a (ambLift β z)
  change turnSpot (ambLift β z) = turnSpot a at he
  rw [he,dist_self,abs_of_pos hs] at hdist
  linarith

private theorem amb_full {β h v : ℝ} (hv : v ∈ Icc 0 h) :
    cylDist (0,0) (1-ambPhase β (β*v),v) ∈ ambLengths h β := by
  let p : ℝ × ℝ := (0,0)
  let q : ℝ × ℝ := (1-ambPhase β (β*v),v)
  have hp : p ∈ cylStrip h := ⟨le_rfl,hv.1.trans hv.2⟩
  have hq : q ∈ cylStrip h := hv
  have hconv : Convex ℝ (cylStrip h) := by
    intro p hp q hq a b ha hb hab
    exact convex_Icc (0:ℝ) h hp hq ha hb hab
  refine ⟨p,hp,q,hq,Set.Subset.antisymm (Set.image_mono (hconv.segment_subset hp hq)) ?_,rfl⟩
  rintro _ ⟨z,_,rfl⟩
  let a := ambLift β z
  let y := Int.fract a
  let f := fun t : ℝ => ambLift β ((1-t) • p + t • q)
  have hf : Continuous f := by unfold f ambLift ambPhase; fun_prop
  have hy : y ∈ Icc (f 0) (f 1) := by
    have hu : f 0 = 0 := by simp [f,p,ambLift,ambPhase]
    have hv' : f 1 = 1 := by simp [f,q,ambLift]
    rw [hu,hv']
    exact ⟨Int.fract_nonneg _,(Int.fract_lt_one _).le⟩
  obtain ⟨t,ht,he⟩ := intermediate_value_Icc zero_le_one hf.continuousOn hy
  rw [segment_eq_image]
  refine ⟨_,⟨t,ht,rfl⟩,?_⟩
  change turnSpot (f t) = turnSpot a
  rw [he]
  exact (turnSpot_period y ⌊a⌋).symm.trans (congrArg turnSpot (Int.fract_add_floor a))

private theorem amb_phase_sinc (β v : ℝ) :
    ambPhase β (β*v) = β^2*v*Real.sinc (2*π*(β*v)) := by
  by_cases hb : β = 0
  · simp [hb,ambPhase]
  by_cases hv : v = 0
  · simp [hv,ambPhase]
  rw [ambPhase,Real.sinc_of_ne_zero (by exact mul_ne_zero (by positivity) (mul_ne_zero hb hv))]
  field_simp

theorem amb_length {h β : ℝ} (hh : 0 < h) (hb : 0 < β) :
    cylLength (β^2) ≤ sInf (ambLengths h β) ∧ sInf (ambLengths h β) < 1 := by
  have hl := amb_lower_aux (h:=h) hb
  have hvpos : 0 < β^2/(1+(β^2)^2) := by positivity
  have hs : ∀ᶠ v : ℝ in 𝓝 0, 1/2 < Real.sinc (2*π*(β*v)) := by
    have hc : Continuous (fun v : ℝ => Real.sinc (2*π*(β*v))) := by fun_prop
    exact (hc.tendsto 0).eventually (Ioi_mem_nhds (by simp; norm_num))
  obtain ⟨v,hv,hv',ht,hs'⟩ := (show ∀ᶠ v in 𝓝[>] (0:ℝ), 0 < v ∧ v ≤ h ∧
      v < β^2/(1+(β^2)^2) ∧ 1/2 < Real.sinc (2*π*(β*v)) from by
    filter_upwards [self_mem_nhdsWithin,mem_nhdsWithin_of_mem_nhds (Iio_mem_nhds hh),
      mem_nhdsWithin_of_mem_nhds (Iio_mem_nhds hvpos),
      eventually_nhdsWithin_of_eventually_nhds hs] with v hv hv' ht hs'
    exact ⟨hv,le_of_lt (show v < h from hv'),ht,hs'⟩).exists
  have hf := amb_full (β:=β) (h:=h) (v:=v) ⟨hv.le,hv'⟩
  refine ⟨le_csInf ⟨_,hf⟩ hl, (csInf_le ⟨_,hl⟩ hf).trans_lt ?_⟩
  have ha : β^2*v*(1/2) < ambPhase β (β*v) := by
    rw [amb_phase_sinc]
    exact mul_lt_mul_of_pos_left hs' (by positivity)
  have hb' : |ambPhase β (β*v)| ≤ β^2*v := by
    rw [amb_phase_sinc,abs_mul,abs_of_pos (by positivity : 0 < β^2*v)]
    exact mul_le_of_le_one_right (by positivity) (Real.abs_sinc_le_one _)
  have hb2 := pow_le_pow_left₀ (abs_nonneg _) hb' 2
  rw [sq_abs] at hb2
  change √(((1-ambPhase β (β*v))-0)^2+(v-0)^2) < 1
  rw [← sq_lt_sq₀ (Real.sqrt_nonneg _) zero_le_one,Real.sq_sqrt (by positivity)]
  have ht' := mul_lt_mul_of_pos_right ((lt_div_iff₀ (by positivity)).mp ht) hv
  nlinarith only [ht',ha,hb2]

theorem amb_length_limit {h : ℝ} (hh : 0 < h) :
    Tendsto (fun β => sInf (ambLengths h β)) (𝓝[>] (0:ℝ)) (𝓝[<] (1:ℝ)) := by
  have hc : ContinuousAt (fun b : ℝ => cylLength (b^2)) 0 := by
    unfold cylLength
    fun_prop (disch := positivity)
  have hl : Tendsto (fun b : ℝ => cylLength (b^2)) (𝓝[>] (0:ℝ)) (𝓝 (1:ℝ)) := by
    simpa [show cylLength 0 = 1 by simp [cylLength]] using (hc.continuousWithinAt (s:=Ioi 0)).tendsto
  refine tendsto_nhdsWithin_iff.mpr ⟨?_,?_⟩
  · apply tendsto_of_tendsto_of_tendsto_of_le_of_le' hl tendsto_const_nhds
    · filter_upwards [self_mem_nhdsWithin] with b hb
      exact (amb_length hh hb).1
    · filter_upwards [self_mem_nhdsWithin] with b hb
      exact (amb_length hh hb).2.le
  · filter_upwards [self_mem_nhdsWithin] with b hb
    exact (amb_length hh hb).2

private theorem amb_deficit {h β : ℝ} (hh : 0 < h) (hb : 0 < β) :
    let L := sInf (ambLengths h β)
    0 < √(1-L^2)/L ∧ √(1-L^2)/L ≤ β^2 := by
  let L := sInf (ambLengths h β)
  obtain ⟨hl,hu⟩ := amb_length hh hb
  change cylLength (β^2) ≤ L at hl
  change L < 1 at hu
  have hp : 0 < L := (cyl_deficit (by positivity : 0 < β^2)).1.trans_le hl
  have hs : 0 < 1-L^2 := by nlinarith
  change 0 < √(1-L^2)/L ∧ √(1-L^2)/L ≤ β^2
  refine ⟨by positivity,?_⟩
  rw [div_le_iff₀ hp,← sq_le_sq₀ (Real.sqrt_nonneg _) (by positivity),
    Real.sq_sqrt hs.le,mul_pow]
  rw [cylLength,div_le_iff₀ (by positivity)] at hl
  have hm := pow_le_pow_left₀ zero_le_one hl 2
  rw [mul_pow,Real.sq_sqrt (by positivity)] at hm
  nlinarith only [hm]

private theorem amb_sin (t : ℝ) : Real.sin t = t * Real.sinc t := by
  by_cases ht : t = 0
  · simp [ht]
  rw [Real.sinc_of_ne_zero ht,mul_div_cancel₀ _ ht]

private def ambEnvelope (h β : ℝ) :=
  h * |Real.sinc (2*π*(β*h))| * |Real.sinc (π*ambPhase β (β*h))| /
    (√(1+β^2)*cylDiameter h)

private theorem amb_envelope {h β : ℝ} (hh : 0 < h) (hb : 0 < β) :
    ambEnvelope h β ≤ ambRatio h β := by
  have hd : 0 < cylDiameter h := by unfold cylDiameter; positivity
  have hk : 0 < cylLip β := by unfold cylLip; positivity
  let d := dist (ambSpot β (0,0)) (ambSpot β (0,h))
  have he : ambEnvelope h β = d / (cylLip β * cylDiameter h * β^2) := by
    unfold d
    rw [dist_comm,ambSpot,ambSpot,turnSpot_dist,ambLift,ambLift]
    have hz : ambPhase β 0 = 0 := by simp [ambPhase]
    simp only [zero_add,mul_zero,hz,sub_zero]
    rw [amb_sin,abs_mul,abs_mul,abs_of_pos Real.pi_pos]
    have hf : |ambPhase β (β*h)| = β^2*h*|Real.sinc (2*π*(β*h))| := by
      rw [amb_phase_sinc,abs_mul,abs_of_pos (by positivity : 0 < β^2*h)]
    rw [hf,ambEnvelope,cylLip]
    field_simp
  rw [he]
  obtain ⟨hs,hl⟩ := amb_deficit hh hb
  unfold ambRatio
  dsimp only
  exact div_le_div_of_nonneg_left dist_nonneg (by positivity)
    (mul_le_mul_of_nonneg_left hl (by positivity))

theorem amb_near_optimal {h K r₀ : ℝ} (hh : 0 < h) (hK : K < h/cylDiameter h)
    (hr : r₀ < 1) :
    ∃ β : ℝ, 0 < β ∧ β < 1 ∧ β*h < 1 ∧ r₀ < sInf (ambLengths h β) ∧
      sInf (ambLengths h β) < 1 ∧ K < ambRatio h β := by
  have hd : 0 < cylDiameter h := by unfold cylDiameter; positivity
  have hc : ContinuousAt (ambEnvelope h) 0 := by
    unfold ambEnvelope ambPhase
    fun_prop (disch := positivity)
  have hlim : Tendsto (ambEnvelope h) (𝓝[>] (0:ℝ)) (𝓝 (h / cylDiameter h)) := by
    have h0 : ambEnvelope h 0 = h / cylDiameter h := by simp [ambEnvelope,ambPhase]
    rw [← h0]
    exact hc.continuousWithinAt
  have h₁ := hlim.eventually (Ioi_mem_nhds hK)
  have h₂ := (tendsto_nhdsWithin_iff.mp (amb_length_limit hh)).1.eventually (Ioi_mem_nhds hr)
  apply Eventually.exists (f:=𝓝[>] (0:ℝ))
  filter_upwards [self_mem_nhdsWithin,mem_nhdsWithin_of_mem_nhds (Iio_mem_nhds zero_lt_one),
    mem_nhdsWithin_of_mem_nhds (Iio_mem_nhds (show 0 < 1/h by positivity)),
    h₁,h₂] with β hb hb1 hb2 h₁' h₂'
  exact ⟨hb,hb1,(lt_div_iff₀ hh).mp hb2,h₂',(amb_length hh hb).2,
    lt_of_lt_of_le h₁' (amb_envelope hh hb)⟩

private theorem amb_transfer {h b : ℝ} (hh : 0 < h) (hb : 0 < b) :
    cylRatio h b ≤ h/cylDiameter h := by
  have hd : 0 < cylDiameter h := by unfold cylDiameter; positivity
  have hk : 0 < cylLip b := by unfold cylLip; positivity
  have hs : 1 ≤ √(1+b^2) := by
    rw [← sq_le_sq₀ zero_le_one (Real.sqrt_nonneg _),Real.sq_sqrt (by positivity)]
    nlinarith
  have hA : 2*π ≤ cylLip b := le_mul_of_one_le_right (by positivity) hs
  rw [cylRatio,(cyl_deficit hb).2.2,dist_comm,cylSpot,cylSpot,turnSpot_dist]
  simp only [zero_add,mul_zero,sub_zero]
  refine (div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_left Real.abs_sin_le_abs
    (by norm_num : (0:ℝ) ≤ 2)) (by positivity)).trans ?_
  rw [abs_of_pos (by positivity : 0 < π*(b*h)),← mul_assoc]
  refine (div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_right hA (by positivity)) (by positivity)).trans ?_
  exact le_of_eq (by field_simp)

/-- Every lower constant fails at each fixed c, even with the global
three-torus Lipschitz bound in the denominator. -/
theorem amb_fixed_sharp {c K r₀ : ℝ} (hc : 1/2 < c) (hr : r₀ < 1)
    (hK : K < √(1-1/(4*c^2))) :
    ∃ h β : ℝ, 0 < h ∧ cylDiameter h = c ∧ 0 < β ∧ β < 1 ∧ β*h < 1 ∧
      r₀ < sInf (ambLengths h β) ∧ sInf (ambLengths h β) < 1 ∧ K < ambRatio h β := by
  obtain ⟨h,b,hh,hd,hb,_,_,_,_,_,ht⟩ := cyl_fixed_sharp hc hr hK
  obtain ⟨β,hβ⟩ := amb_near_optimal hh (ht.trans_le (amb_transfer hh hb)) hr
  exact ⟨h,β,hh,hd,hβ⟩

theorem amb_uniform_sharp {K r₀ : ℝ} (hK : K < √3/2) (hr : r₀ < 1) :
    ∃ h β : ℝ, 0 < h ∧ cylDiameter h < 1 ∧ 0 < β ∧ β < 1 ∧ β*h < 1 ∧
      r₀ < sInf (ambLengths h β) ∧ sInf (ambLengths h β) < 1 ∧ K < ambRatio h β := by
  obtain ⟨h,b,hh,hd,hb,_,_,_,_,_,ht⟩ := cyl_uniform_sharp hK hr
  obtain ⟨β,hβ⟩ := amb_near_optimal hh (ht.trans_le (amb_transfer hh hb)) hr
  exact ⟨h,β,hh,hd,hβ⟩

theorem amb_unrestricted_sharp {K r₀ : ℝ} (hK : K < 1) (hr : r₀ < 1) :
    ∃ h β : ℝ, 0 < h ∧ 0 < β ∧ β < 1 ∧ β*h < 1 ∧
      r₀ < sInf (ambLengths h β) ∧ sInf (ambLengths h β) < 1 ∧ K < ambRatio h β := by
  obtain ⟨h,b,hh,hb,_,_,_,_,_,ht⟩ := cyl_unrestricted_sharp hK hr
  obtain ⟨β,hβ⟩ := amb_near_optimal hh (ht.trans_le (amb_transfer hh hb)) hr
  exact ⟨h,β,hh,hβ⟩

end
end PhaseScan

#print axioms PhaseScan.amb_restriction
#print axioms PhaseScan.amb_analytic
#print axioms PhaseScan.amb_thin
#print axioms PhaseScan.amb_period
#print axioms PhaseScan.amb_lipschitz
#print axioms PhaseScan.amb_length
#print axioms PhaseScan.amb_length_limit
#print axioms PhaseScan.amb_near_optimal
#print axioms PhaseScan.amb_fixed_sharp
#print axioms PhaseScan.amb_uniform_sharp
#print axioms PhaseScan.amb_unrestricted_sharp
