import Mathlib.Analysis.SpecialFunctions.Trigonometric.Sinc
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Deriv
import Mathlib.Analysis.Analytic.Constructions
import Mathlib.Analysis.Normed.Group.BallSphere
import Mathlib.Analysis.Complex.Basic
import Mathlib.Analysis.Convex.Segment
import Mathlib.Tactic.LinearCombination
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.NormNum



/-!
An explicit Euclidean screen on a unit-period flat cylinder. Coordinates
are unwrapped turns and transverse arclength. cylDist is Euclidean distance on the cover. The plane is identified with ℂ.
-/
namespace PhaseScan
open Real Set Filter Topology
noncomputable section

def turnSpot (x : ℝ) : ℂ := ⟨Real.cos (2*π*x), Real.sin (2*π*x)⟩

def cylSpot (β : ℝ) (p : ℝ × ℝ) : ℂ := turnSpot (p.1 + β*p.2)

def cylDist (p q : ℝ × ℝ) : ℝ := √((q.1-p.1)^2+(q.2-p.2)^2)

def cylStrip (h : ℝ) : Set (ℝ × ℝ) := {p | p.2 ∈ Icc 0 h}

def cylLength (β : ℝ) : ℝ := 1 / √(1+β^2)

def cylDiameter (h : ℝ) : ℝ := √(h^2+1/4)

def cylLip (β : ℝ) : ℝ := 2*π*√(1+β^2)

theorem turnSpot_analytic : AnalyticOnNhd ℝ turnSpot univ := by
  intro x _
  have hs : AnalyticAt ℝ (fun t : ℝ => 2*π*t) x := analyticAt_const.mul analyticAt_id
  have hc := (Complex.ofRealCLM.analyticAt _).comp (Real.analyticAt_cos.comp hs)
  have hd := (Complex.ofRealCLM.analyticAt _).comp (Real.analyticAt_sin.comp hs)
  have he : turnSpot = (Complex.ofRealCLM ∘ Real.cos ∘ (fun t : ℝ => 2*π*t)) +
      (Complex.ofRealCLM ∘ Real.sin ∘ (fun t : ℝ => 2*π*t)) * (fun _ : ℝ => Complex.I) := by
    funext t
    exact (Complex.re_add_im (turnSpot t)).symm
  rw [he]
  exact hc.add (hd.mul analyticAt_const)

theorem cylSpot_analytic (β : ℝ) : AnalyticOnNhd ℝ (cylSpot β) univ := by
  intro p _
  have h : AnalyticAt ℝ (fun u : ℝ × ℝ => u.1 + β*u.2) p :=
    ((ContinuousLinearMap.fst ℝ ℝ ℝ).analyticAt p).add
      (analyticAt_const.mul ((ContinuousLinearMap.snd ℝ ℝ ℝ).analyticAt p))
  exact (turnSpot_analytic _ (mem_univ _)).comp h

theorem turnSpot_unit (x : ℝ) : ‖turnSpot x‖ = 1 := by
  apply (sq_eq_sq₀ (norm_nonneg _) zero_le_one).mp
  rw [← Complex.normSq_eq_norm_sq,Complex.normSq_apply]
  simp only [turnSpot]
  nlinarith only [Real.sin_sq_add_cos_sq (2*π*x)]

theorem cylSpot_thin (β : ℝ) (S : Set (ℝ × ℝ)) :
    interior (cylSpot β '' S) = ∅ := by
  have hs : cylSpot β '' S ⊆ Metric.sphere (0:ℂ) 1 := by
    rintro _ ⟨p,_,rfl⟩
    rw [Metric.mem_sphere,dist_zero_right]
    exact turnSpot_unit _
  exact Set.eq_empty_of_subset_empty
    ((interior_mono hs).trans_eq (interior_sphere (0:ℂ) one_ne_zero))

theorem turnSpot_dist (x y : ℝ) : dist (turnSpot x) (turnSpot y) =
    2 * |Real.sin (π * (x-y))| := by
  have he : Real.cos (2*π*x - 2*π*y) = 1-2*Real.sin (π*(x-y))^2 := by
    rw [show 2*π*x - 2*π*y = 2*(π*(x-y)) by ring, Real.cos_two_mul]
    linarith [Real.sin_sq_add_cos_sq (π*(x-y))]
  rw [Real.cos_sub] at he
  apply (sq_eq_sq₀ dist_nonneg (by positivity)).mp
  rw [dist_eq_norm, ← Complex.normSq_eq_norm_sq, Complex.normSq_apply, mul_pow, sq_abs]
  simp only [Complex.sub_re,Complex.sub_im,turnSpot]
  nlinarith only [he,Real.sin_sq_add_cos_sq (2*π*x), Real.sin_sq_add_cos_sq (2*π*y)]


theorem turnSpot_period (x : ℝ) (n : ℤ) : turnSpot (x+n) = turnSpot x := by
  apply dist_eq_zero.mp
  rw [turnSpot_dist, add_sub_cancel_left, mul_comm π, Real.sin_int_mul_pi, abs_zero, mul_zero]

theorem cyl_winding (β u v : ℝ) (n : ℤ) : cylSpot β (u+n,v) = cylSpot β (u,v) := by
  change turnSpot (u+n+β*v) = turnSpot (u+β*v)
  rw [add_right_comm,turnSpot_period]

private theorem strip_convex (h : ℝ) : Convex ℝ (cylStrip h) := by
  intro p hp q hq a b ha hb hab
  exact convex_Icc (0:ℝ) h hp hq ha hb hab

private theorem cyl_gain (β : ℝ) (p q : ℝ × ℝ) :
    |(q.1+β*q.2)-(p.1+β*p.2)| ≤ √(1+β^2) * cylDist p q := by
  unfold cylDist
  rw [← sq_le_sq₀ (abs_nonneg _) (by positivity),sq_abs,mul_pow,Real.sq_sqrt (by positivity),
    Real.sq_sqrt (by positivity)]
  nlinarith only [sq_nonneg ((q.2-p.2)-β*(q.1-p.1))]

theorem cyl_lipschitz (β : ℝ) (p q : ℝ × ℝ) :
    dist (cylSpot β p) (cylSpot β q) ≤ cylLip β * cylDist p q := by
  rw [dist_comm, cylSpot, cylSpot, turnSpot_dist]
  refine (mul_le_mul_of_nonneg_left Real.abs_sin_le_abs (by norm_num : (0:ℝ) ≤ 2)).trans ?_
  rw [abs_mul,abs_of_pos Real.pi_pos,← mul_assoc,cylLip,mul_assoc (2*π)]
  exact mul_le_mul_of_nonneg_left (cyl_gain β p q) (by positivity)

private theorem cyl_full_turn {β h : ℝ} {p q : ℝ × ℝ} (hp : p ∈ cylStrip h)
    (full : cylSpot β '' segment ℝ p q = cylSpot β '' cylStrip h) :
    1 ≤ |(q.1+β*q.2)-(p.1+β*p.2)| := by
  by_contra! small
  let a := p.1 + β*p.2
  let b := q.1 + β*q.2
  let m := (a+b+1)/2
  change |b-a| < 1 at small
  obtain ⟨s1,s2⟩ := abs_lt.mp small
  have hm : turnSpot m ∈ cylSpot β '' segment ℝ p q := by
    rw [full]
    refine ⟨(m-β*p.2,p.2),hp,?_⟩
    change turnSpot (m-β*p.2 + β*p.2) = turnSpot m
    rw [sub_add_cancel]
  obtain ⟨_,⟨s,t,hs,ht,hst,rfl⟩,he⟩ := hm
  let z := s*a + t*b
  have hspot : turnSpot z = turnSpot m := by
    change turnSpot (s*p.1+t*q.1 + β*(s*p.2+t*q.2)) = turnSpot m at he
    rwa [show s*p.1+t*q.1 + β*(s*p.2+t*q.2) = z by unfold z a b; ring] at he
  have hz : m-z ∈ Ioo (0:ℝ) 1 := by
    have ha : m-a ∈ Ioo (0:ℝ) 1 := by unfold m; constructor <;> linarith
    have hb : m-b ∈ Ioo (0:ℝ) 1 := by unfold m; constructor <;> linarith
    have hz' : s*(m-a) + t*(m-b) ∈ Ioo (0:ℝ) 1 := convex_Ioo 0 1 ha hb hs ht hst
    rw [show s*(m-a)+t*(m-b) = m-z by unfold z; linear_combination m * hst] at hz'
    exact hz'
  have hp' : 0 < Real.sin (π*(m-z)) :=
    Real.sin_pos_of_pos_of_lt_pi (mul_pos Real.pi_pos hz.1)
      (by simpa using mul_lt_mul_of_pos_left hz.2 Real.pi_pos)
  have hdist := turnSpot_dist m z
  rw [hspot,dist_self,abs_of_pos hp'] at hdist
  linarith

/-- Shortest full-image straight scan in turns on the cylinder, measured
with the Euclidean length on its covering strip. -/
theorem cyl_minimum {h β : ℝ} (hb : 0 < β) (hf : β ≤ h) :
    IsLeast {l : ℝ | ∃ p ∈ cylStrip h, ∃ q ∈ cylStrip h,
        cylSpot β '' segment ℝ p q = cylSpot β '' cylStrip h ∧ l = cylDist p q}
      (cylLength β) := by
  have hd : 0 < 1+β^2 := by positivity
  constructor
  · let p : ℝ × ℝ := (0,0)
    let q : ℝ × ℝ := (1/(1+β^2),β/(1+β^2))
    have hp : p ∈ cylStrip h := ⟨le_rfl,hb.le.trans hf⟩
    have hq : q ∈ cylStrip h := by
      change β/(1+β^2) ∈ Icc 0 h
      exact ⟨by positivity, (div_le_self hb.le (by nlinarith)).trans hf⟩
    refine ⟨p,hp,q,hq,Set.Subset.antisymm (Set.image_mono ((strip_convex h).segment_subset hp hq)) ?_,?_⟩
    · rintro _ ⟨z,_,rfl⟩
      let a := z.1+β*z.2
      let t := Int.fract a
      have ht : 0 ≤ t := Int.fract_nonneg a
      have ht' : t ≤ 1 := (Int.fract_lt_one a).le
      refine ⟨(1-t) • p + t • q,⟨1-t,t,sub_nonneg.mpr ht',ht,by ring,rfl⟩,?_⟩
      rw [cylSpot,cylSpot]
      simp only [p,q,Prod.fst_add,Prod.snd_add,Prod.smul_fst,Prod.smul_snd,
        smul_eq_mul,mul_zero,zero_add]
      rw [show t*(1/(1+β^2)) + β*(t*(β/(1+β^2))) = t by field_simp]
      exact (turnSpot_period t ⌊a⌋).symm.trans (congrArg turnSpot (Int.fract_add_floor a))
    · change 1 / √(1+β^2) = √((1/(1+β^2)-0)^2+(β/(1+β^2)-0)^2)
      rw [← sq_eq_sq₀ (by positivity) (by positivity),div_pow,Real.sq_sqrt hd.le,
        Real.sq_sqrt (by positivity)]
      field_simp
      ring
  · rintro _ ⟨p,hp,q,_,full,rfl⟩
    rw [cylLength, div_le_iff₀ (by positivity),mul_comm]
    exact (cyl_full_turn hp full).trans (cyl_gain β p q)

theorem cyl_deficit {β : ℝ} (hb : 0 < β) :
    0 < cylLength β ∧ cylLength β < 1 ∧ √(1-(cylLength β)^2)/cylLength β = β := by
  have hd : 0 < 1+β^2 := by positivity
  have hl : 0 < cylLength β := by unfold cylLength; positivity
  have hu : cylLength β < 1 := by
    rw [cylLength,div_lt_iff₀ (by positivity), one_mul, ← sq_lt_sq₀ (by norm_num) (by positivity),
      Real.sq_sqrt hd.le]
    nlinarith
  refine ⟨hl,hu,?_⟩
  rw [div_eq_iff hl.ne',← sq_eq_sq₀ (Real.sqrt_nonneg _) (mul_pos hb hl).le,
    Real.sq_sqrt (by nlinarith),mul_pow,cylLength,div_pow,Real.sq_sqrt hd.le]
  field_simp
  ring

def cylRatio (h β : ℝ) : ℝ :=
  dist (cylSpot β (0,0)) (cylSpot β (0,h)) /
    (cylLip β * cylDiameter h * (√(1-(cylLength β)^2)/cylLength β))

theorem cyl_ratio_limit {h : ℝ} (hh : 0 < h) :
    Tendsto (cylRatio h) (𝓝[>] (0:ℝ)) (𝓝 (h / cylDiameter h)) := by
  have hd : 0 < cylDiameter h := by unfold cylDiameter; positivity
  let f : ℝ → ℝ := fun b => h * |Real.sinc (π*(b*h))| / (√(1+b^2) * cylDiameter h)
  have hcont : ContinuousAt f 0 := by
    unfold f
    fun_prop (disch := positivity)
  have hlim : Tendsto f (𝓝[>] (0:ℝ)) (𝓝 (h / cylDiameter h)) := by
    have h0 : f 0 = h / cylDiameter h := by simp [f]
    rw [← h0]
    exact hcont.continuousWithinAt
  apply hlim.congr'
  filter_upwards [self_mem_nhdsWithin] with β hb
  change 0 < β at hb
  have hp : 0 < π*(β*h) := by positivity
  rw [cylRatio,(cyl_deficit hb).2.2,dist_comm,cylSpot,cylSpot,turnSpot_dist]
  simp only [zero_add,mul_zero,sub_zero]
  unfold f cylLip
  rw [Real.sinc_of_ne_zero hp.ne',abs_div,abs_of_pos hp]
  field_simp

/-- Diameter on the quotient by integer horizontal translation. The
half-turn opposite the initial point, on the other boundary, attains it. -/
theorem cyl_diameter {h : ℝ} :
    (∀ p ∈ cylStrip h, ∀ q ∈ cylStrip h, ∃ n : ℤ,
      cylDist p (q.1+n,q.2) ≤ cylDiameter h) ∧
    (∀ n : ℤ, cylDiameter h ≤ cylDist (0,0) (1/2+n,h)) := by
  constructor
  · intro p hp q hq
    let n := ⌊p.1-q.1+1/2⌋
    have hl : (n:ℝ) ≤ p.1-q.1+1/2 := Int.floor_le _
    have hu : p.1-q.1+1/2 < (n:ℝ)+1 := Int.lt_floor_add_one _
    have he : |q.1+(n:ℝ)-p.1| ≤ 1/2 := abs_le.mpr ⟨by linarith,by linarith⟩
    have hy : |q.2-p.2| ≤ h := by
      change p.2 ∈ Icc 0 h at hp
      change q.2 ∈ Icc 0 h at hq
      exact abs_le.mpr ⟨by linarith [hp.2,hq.1],by linarith [hp.1,hq.2]⟩
    refine ⟨n,Real.sqrt_le_sqrt ?_⟩
    change (q.1+(n:ℝ)-p.1)^2+(q.2-p.2)^2 ≤ h^2+1/4
    have h1 := pow_le_pow_left₀ (abs_nonneg _) he 2
    have h2 := pow_le_pow_left₀ (abs_nonneg _) hy 2
    rw [sq_abs] at h1 h2
    linarith
  · intro n
    apply Real.sqrt_le_sqrt
    change h^2+1/4 ≤ (1/2+(n:ℝ)-0)^2+(h-0)^2
    by_cases hn : 0 ≤ n
    · have hn' : 0 ≤ (n:ℝ) := by exact_mod_cast hn
      nlinarith [sq_nonneg (n:ℝ)]
    · have hn' : (n:ℝ) ≤ -1 := by exact_mod_cast (by omega : n ≤ -1)
      nlinarith [sq_nonneg ((n:ℝ)+1)]

theorem cyl_length_limit : Tendsto cylLength (𝓝[>] (0:ℝ)) (𝓝[<] (1:ℝ)) := by
  have hc : ContinuousAt cylLength 0 := by
    unfold cylLength
    fun_prop (disch := positivity)
  refine tendsto_nhdsWithin_iff.mpr ⟨?_,?_⟩
  · simpa [show cylLength 0 = 1 by simp [cylLength]] using (hc.continuousWithinAt (s:=Ioi 0)).tendsto
  · filter_upwards [self_mem_nhdsWithin] with b hb
    exact (cyl_deficit hb).2.1

/-- A target coefficient strictly below h/D fails even if the scan
length is required to be strictly larger than any given threshold below one. -/
theorem cyl_near_optimal {h K r₀ : ℝ} (hh : 0 < h) (hK : K < h/cylDiameter h)
    (hr : r₀ < 1) :
    ∃ β : ℝ, 0 < β ∧ β ≤ h ∧ β < 1 ∧ β*h < 1 ∧ r₀ < cylLength β ∧ cylLength β < 1 ∧
      K < cylRatio h β := by
  have h₁ := (cyl_ratio_limit hh).eventually (Ioi_mem_nhds hK)
  have h₂ := (tendsto_nhdsWithin_iff.mp cyl_length_limit).1.eventually (Ioi_mem_nhds hr)
  obtain ⟨β,hb,hbh,hb1,hb2,h₁',h₂'⟩ := (show ∀ᶠ β in 𝓝[>] (0:ℝ), 0 < β ∧ β ≤ h ∧ β < 1 ∧ β*h < 1 ∧
      K < cylRatio h β ∧ r₀ < cylLength β from by
    filter_upwards [self_mem_nhdsWithin,mem_nhdsWithin_of_mem_nhds (Iio_mem_nhds hh),
      mem_nhdsWithin_of_mem_nhds (Iio_mem_nhds zero_lt_one),
      mem_nhdsWithin_of_mem_nhds (Iio_mem_nhds (show 0 < 1/h by positivity)),
      h₁,h₂] with β hb hbh hb1 hb2 h₁' h₂'
    exact ⟨hb,le_of_lt (show β < h from hbh),hb1,(lt_div_iff₀ hh).mp hb2,h₁',h₂'⟩).exists
  exact ⟨β,hb,hbh,hb1,hb2,h₂',(cyl_deficit hb).2.1,h₁'⟩

theorem cyl_fixed_sharp {c K r₀ : ℝ} (hc : 1/2 < c) (hr : r₀ < 1)
    (hK : K < √(1-1/(4*c^2))) :
    ∃ h β : ℝ, 0 < h ∧ cylDiameter h = c ∧ 0 < β ∧ β ≤ h ∧ β < 1 ∧ β*h < 1 ∧
      r₀ < cylLength β ∧ cylLength β < 1 ∧ K < cylRatio h β := by
  let h := √(c^2-1/4)
  have hc0 : 0 < c := by linarith
  have hh2 : 0 < c^2-1/4 := by nlinarith
  have hh : 0 < h := Real.sqrt_pos.mpr hh2
  have sq : h^2 = c^2-1/4 := Real.sq_sqrt hh2.le
  have hd : cylDiameter h = c := by
    unfold cylDiameter
    rw [sq,sub_add_cancel,Real.sqrt_sq hc0.le]
  have he : √(1-1/(4*c^2)) = h/cylDiameter h := by
    rw [hd,← sq_eq_sq₀ (Real.sqrt_nonneg _) (by positivity),
      Real.sq_sqrt (sub_nonneg.mpr (by rw [div_le_iff₀ (by positivity)]; nlinarith)),div_pow,sq]
    field_simp
  rw [he] at hK
  obtain ⟨β,hβ⟩ := cyl_near_optimal hh hK hr
  exact ⟨h,β,hh,hd,hβ⟩

private theorem cyl_choose {K t : ℝ} (ht : 0 < t) (ht1 : t ≤ 1) (hK : K < t) :
    ∃ c : ℝ, 1/2 < c ∧ (t = √3/2 → c < 1) ∧ K < √(1-1/(4*c^2)) := by
  obtain ⟨u,hu,hu'⟩ := exists_between (max_lt hK ht)
  have hu0 : 0 < u := (le_max_right _ _).trans_lt hu
  have huu : u < 1 := hu'.trans_le ht1
  have hsq : 0 < 1-u^2 := by nlinarith
  let v := √(1-u^2)
  have hv : 0 < v := Real.sqrt_pos.mpr hsq
  have hv2 : v^2 = 1-u^2 := Real.sq_sqrt hsq.le
  have hv1 : v < 1 := by nlinarith
  let c := 1/(2*v)
  have hc : 1/2 < c := by unfold c; rw [lt_div_iff₀ (by positivity)]; linarith
  refine ⟨c,hc,?_,?_⟩
  · intro ht'
    rw [ht'] at hu'
    have hs : (√3) ^ 2 = 3 := Real.sq_sqrt (by norm_num)
    have hvh : 1/2 < v := by nlinarith
    unfold c
    rw [div_lt_iff₀ (by positivity)]
    linarith
  · have he : 1 / (4*c^2) = v^2 := by unfold c; field_simp; ring
    rw [he,hv2,sub_sub_cancel,Real.sqrt_sq hu0.le]
    exact (le_max_left _ _).trans_lt hu

/-- The uniform leading coefficient for cylinders of diameter below one
cannot be smaller than √3/2. -/
theorem cyl_uniform_sharp {K r₀ : ℝ} (hK : K < √3/2) (hr : r₀ < 1) :
    ∃ h β : ℝ, 0 < h ∧ cylDiameter h < 1 ∧ 0 < β ∧ β ≤ h ∧ β < 1 ∧ β*h < 1 ∧
      r₀ < cylLength β ∧ cylLength β < 1 ∧ K < cylRatio h β := by
  have hs : (√3) ^ 2 = 3 := Real.sq_sqrt (by norm_num)
  obtain ⟨c,hc,hc',hl⟩ := cyl_choose (by positivity) (by nlinarith) hK
  obtain ⟨h,β,hh,hd,hb⟩ := cyl_fixed_sharp hc hr hl
  exact ⟨h,β,hh,hd.trans_lt (hc' rfl),hb⟩

/-- Without a diameter restriction the best uniform coefficient is at least one. -/
theorem cyl_unrestricted_sharp {K r₀ : ℝ} (hK : K < 1) (hr : r₀ < 1) :
    ∃ h β : ℝ, 0 < h ∧ 0 < β ∧ β ≤ h ∧ β < 1 ∧ β*h < 1 ∧
      r₀ < cylLength β ∧ cylLength β < 1 ∧ K < cylRatio h β := by
  obtain ⟨c,hc,_,hl⟩ := cyl_choose zero_lt_one le_rfl hK
  obtain ⟨h,β,hh,_,hb⟩ := cyl_fixed_sharp hc hr hl
  exact ⟨h,β,hh,hb⟩

/-- In ambient coordinates, a point (u,v) corresponds to
(u,√(1-β²)v,βv). Its spot is the single integral character (1,0,1). -/
def cylEmbed (β : ℝ) (p : ℝ × ℝ) : ℝ × ℝ × ℝ :=
  (p.1,√(1-β^2)*p.2,β*p.2)

def cylCharacter (x : ℝ × ℝ × ℝ) := turnSpot (x.1 + x.2.2)

theorem cylCharacter_analytic : AnalyticOnNhd ℝ cylCharacter univ := by
  intro p _
  have h : AnalyticAt ℝ (fun u : ℝ × ℝ × ℝ => u.1 + u.2.2) p :=
    ((ContinuousLinearMap.fst ℝ ℝ (ℝ × ℝ)).analyticAt p).add
      (((ContinuousLinearMap.snd ℝ ℝ ℝ).analyticAt _).comp
        ((ContinuousLinearMap.snd ℝ ℝ (ℝ × ℝ)).analyticAt p))
  exact (turnSpot_analytic _ (mem_univ _)).comp h

theorem cyl_restriction (β : ℝ) (p : ℝ × ℝ) :
    cylCharacter (cylEmbed β p) = cylSpot β p := rfl

theorem cyl_ambient_period (x y z : ℝ) (i j k : ℤ) :
    cylCharacter (x+i,y+j,z+k) = cylCharacter (x,y,z) := by
  change turnSpot (x+i+(z+k)) = turnSpot (x+z)
  rw [show x+i+(z+k) = x+z+((i+k:ℤ):ℝ) by push_cast; ring, turnSpot_period]

theorem cyl_isometric {β : ℝ} (hb : 0 < β) (hb' : β < 1) (p q : ℝ × ℝ) :
    let x := cylEmbed β p
    let y := cylEmbed β q
    √((y.1-x.1)^2+(y.2.1-x.2.1)^2+(y.2.2-x.2.2)^2) = cylDist p q := by
  simp only [cylEmbed,cylDist]
  congr 1
  rw [← mul_sub,← mul_sub,mul_pow,mul_pow,Real.sq_sqrt (by nlinarith)]
  ring

/-- No further identifications of the strip occur in the ambient torus.
The bound βh < 1 separates distinct transverse coordinates. -/
theorem cyl_no_return {β h : ℝ} (hb : 0 < β) (hh : β*h < 1)
    {p q : ℝ × ℝ} (hp : p ∈ cylStrip h) (hq : q ∈ cylStrip h) :
    (∃ i j k : ℤ, cylEmbed β q = cylEmbed β p + ((i:ℝ),(j:ℝ),(k:ℝ))) ↔
    q.2 = p.2 ∧ ∃ i : ℤ, q.1 = p.1 + i := by
  constructor
  · rintro ⟨i,j,k,he⟩
    have hz : β*q.2 = β*p.2 + k := congrArg (fun x => x.2.2) he
    change p.2 ∈ Icc 0 h at hp
    change q.2 ∈ Icc 0 h at hq
    have hkl : (-1:ℝ) < k := by
      linarith [mul_nonneg hb.le hq.1,mul_le_mul_of_nonneg_left hp.2 hb.le]
    have hku : (k:ℝ) < 1 := by
      linarith [mul_nonneg hb.le hp.1,mul_le_mul_of_nonneg_left hq.2 hb.le]
    have hl : -1 < k := by exact_mod_cast hkl
    have hu : k < 1 := by exact_mod_cast hku
    rw [show k = 0 by omega, Int.cast_zero,add_zero] at hz
    exact ⟨mul_left_cancel₀ hb.ne' hz,i,congrArg Prod.fst he⟩
  · rintro ⟨he,i,hi⟩
    refine ⟨i,0,0,?_⟩
    simp [cylEmbed,he,hi]

end
end PhaseScan

#print axioms PhaseScan.turnSpot_analytic
#print axioms PhaseScan.cylSpot_analytic
#print axioms PhaseScan.turnSpot_unit
#print axioms PhaseScan.cylSpot_thin
#print axioms PhaseScan.turnSpot_dist
#print axioms PhaseScan.turnSpot_period
#print axioms PhaseScan.cyl_winding
#print axioms PhaseScan.cyl_lipschitz
#print axioms PhaseScan.cyl_minimum
#print axioms PhaseScan.cyl_deficit
#print axioms PhaseScan.cyl_ratio_limit
#print axioms PhaseScan.cyl_diameter
#print axioms PhaseScan.cyl_length_limit
#print axioms PhaseScan.cyl_near_optimal
#print axioms PhaseScan.cyl_fixed_sharp
#print axioms PhaseScan.cyl_uniform_sharp
#print axioms PhaseScan.cyl_unrestricted_sharp
#print axioms PhaseScan.cylCharacter_analytic
#print axioms PhaseScan.cyl_restriction
#print axioms PhaseScan.cyl_ambient_period
#print axioms PhaseScan.cyl_isometric
#print axioms PhaseScan.cyl_no_return
