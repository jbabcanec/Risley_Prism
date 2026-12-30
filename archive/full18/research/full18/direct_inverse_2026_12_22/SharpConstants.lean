import SharpUpper
import SharpExamples

/-!
Sharp constants for the same class of estimates, with a Euclidean
source plane and Euclidean screen. The coordinate conversion on the
source is (u,v) ↦ u+iv so its norm is the cylinder's covering distance.
-/
namespace PhaseScan
open Real Set Filter Topology
open scoped RealInnerProductSpace
noncomputable section

private def flatBox (h : ℝ) : Set ℂ := {x | x.im ∈ Icc 0 h}
private def flatLift (β : ℝ) (x : ℂ) : ℝ := x.re + β*x.im
private def flatSpot (β : ℝ) (x : ℂ) : ℂ := turnSpot (flatLift β x)

theorem plane_cyl_metric (p q : ℂ) :
    ‖q-p‖ = cylDist (p.re,p.im) (q.re,q.im) := by
  simp only [Complex.norm_def,Complex.normSq_apply,Complex.sub_re,Complex.sub_im,cylDist,sq]

private theorem flat_inner (x : ℂ) : ⟪x,(1:ℂ)⟫ = x.re := by
  have eq := norm_sub_sq_real x 1
  rw [← Complex.normSq_eq_norm_sq,← Complex.normSq_eq_norm_sq,
    Complex.normSq_apply,Complex.normSq_apply,norm_one] at eq
  simp only [Complex.sub_re,Complex.sub_im,Complex.one_re,Complex.one_im] at eq
  linarith only [eq]

private theorem flat_convex (h : ℝ) : Convex ℝ (flatBox h) := by
  intro p hp q hq a b ha hb hab
  change (a • p + b • q).im ∈ Icc 0 h
  rw [Complex.add_im,Complex.smul_im,Complex.smul_im]
  exact convex_Icc (0:ℝ) h hp hq ha hb hab

private theorem flat_line (h : ℝ) (x : ℂ) (hx : x ∈ flatBox h) (a : ℝ) :
    x+a • (1:ℂ) ∈ flatBox h := by
  simpa [flatBox] using hx

private theorem flat_reps (β h : ℝ) :
    Representatives (flatBox h) (flatLift β) 1 (cylDiameter h) := by
  intro x hx y hy hxy s
  let u := x+s • (1:ℂ)
  have hu := flat_line h x hx s
  obtain ⟨n,hn⟩ := (cyl_diameter (h:=h)).1 (u.re,u.im) hu (y.re,y.im) hy
  refine ⟨y + n,n,?_,?_,?_,?_⟩
  · simpa [flatBox] using hy
  · simp only [flatLift, Complex.add_im,Complex.add_re,Complex.intCast_im,
      Complex.intCast_re,add_zero]
    ring
  · rw [flat_inner,Complex.sub_re,Complex.add_re,Complex.intCast_re,norm_one]
    rw [flat_inner,Complex.sub_re] at hxy
    linarith
  · rw [← sub_add_eq_sub_sub,plane_cyl_metric]
    have he : ((y+n).re,(y+n).im) = (y.re+n,y.im) := by simp
    rw [he]
    exact hn

private theorem flat_step (β h : ℝ)
    (x : ℂ) (_hx : x ∈ flatBox h) (y : ℂ) (_hy : y ∈ flatBox h)
    (hd : ‖y-x‖ ≤ cylLength β * ‖(1:ℂ)‖) :
    flatLift β y - flatLift β x ≤ 1 := by
  have hh : 0 < 1+β^2 := by positivity
  have hb : |flatLift β y - flatLift β x| ≤ √(1+β^2) * ‖y-x‖ := by
    rw [← sq_le_sq₀ (abs_nonneg _) (by positivity),sq_abs,mul_pow,Real.sq_sqrt hh.le,
      ← Complex.normSq_eq_norm_sq,Complex.normSq_apply,Complex.sub_re,Complex.sub_im]
    unfold flatLift
    nlinarith only [sq_nonneg ((y.im-x.im)-β*(y.re-x.re))]
  refine ((le_abs_self _).trans hb).trans ((mul_le_mul_of_nonneg_left hd
    (Real.sqrt_nonneg _)).trans_eq ?_)
  rw [norm_one,mul_one,cylLength]
  field_simp

private theorem flat_lip (β h : ℝ)
    (u : ℂ) (_hu : u ∈ flatBox h) (t : ℝ) :
    dist (flatSpot β u) (flatSpot β (u+t • (1:ℂ))) ≤ cylLip β * (|t| * ‖(1:ℂ)‖) := by
  have he := cyl_lipschitz β (u.re,u.im) ((u+t • (1:ℂ)).re,(u+t • (1:ℂ)).im)
  rw [← plane_cyl_metric,add_sub_cancel_left,norm_smul,Real.norm_eq_abs] at he
  exact he

private theorem flat_cont (β h : ℝ) : ContinuousOn (flatLift β) (flatBox h) :=
  (Complex.continuous_re.add (continuous_const.mul Complex.continuous_im)).continuousOn

private theorem flat_factor (β h : ℝ)
    (u : ℂ) (_hu : u ∈ flatBox h) (v : ℂ) (_hv : v ∈ flatBox h) (he : flatLift β u = flatLift β v) :
    flatSpot β u = flatSpot β v := congrArg turnSpot he

private theorem flat_obstruction {β h C : ℝ} (hh : 0 < h) (hb : 0 < β)
    (hC : C < cylRatio h β)
    (bound : ∀ x ∈ flatBox h, ∀ y ∈ flatBox h, ⟪y - x,(1:ℂ)⟫ = 0 →
      dist (flatSpot β x) (flatSpot β y) ≤ cylLip β *
        (cylDiameter h * √(1-(cylLength β)^2) / cylLength β) * C) :
    False := by
  let y : ℂ := ⟨0,h⟩
  have hx : (0:ℂ) ∈ flatBox h := ⟨le_refl 0,hh.le⟩
  have hy : y ∈ flatBox h := ⟨hh.le,le_refl h⟩
  have hxy : ⟪y-(0:ℂ),(1:ℂ)⟫ = 0 := by rw [sub_zero,flat_inner]
  have he := bound 0 hx y hy hxy
  apply (not_lt_of_ge (show cylRatio h β ≤ C from ?_)) hC
  have hpos : 0 < cylLip β * cylDiameter h * (√(1-(cylLength β)^2)/cylLength β) := by
    rw [(cyl_deficit hb).2.2]
    unfold cylLip cylDiameter
    positivity
  apply (div_le_iff₀ hpos).mpr
  exact he.trans_eq (by ring)

/-- Admissible asymptotic coefficients on Euclidean planes in the
winding regime, with all data allowed to vary as ρ tends to one. -/
def WindingCoefficient (C : ℝ) : Prop :=
  ∀ ε : ℝ, 0 < ε →
    ∀ᶠ ρ : ℝ in 𝓝[<] 1,
    ∀ {B : Set ℂ} {g : ℂ → ℝ} {z : ℂ} {D W : ℝ} {F : ℂ → ℂ} {K : ℝ},
    Convex ℝ B →
    (∀ x ∈ B, ∀ a : ℝ, x + a • z ∈ B) →
    Representatives B g z D →
    (∀ x ∈ B, ∀ y ∈ B, ‖y - x‖ ≤ ρ * W → g y - g x ≤ 1) →
    ContinuousOn g B → 0 < ‖z‖ → D < W → ‖z‖ ≤ W → W ≤ 2*D →
    ρ*W ≤ ‖z‖ → 0 ≤ K →
    (∀ u ∈ B, ∀ t : ℝ, dist (F u) (F (u+t • z)) ≤ K * (|t| * ‖z‖)) →
    (∀ u ∈ B, ∀ v ∈ B, g u = g v → F u = F v) →
    ∀ x ∈ B, ∀ y ∈ B, ⟪y - x, z⟫ = 0 →
    dist (F x) (F y) ≤ K * (D * Real.sqrt (1-ρ^2) / ρ) *
      (C + ε)

/-- Admissible asymptotic coefficients at a specified ratio D/P. -/
def RatioCoefficient (c C : ℝ) : Prop :=
  ∀ ε : ℝ, 0 < ε →
    ∀ᶠ r : ℝ in 𝓝[<] 1,
    ∀ {B : Set ℂ} {g : ℂ → ℝ} {z : ℂ} {D : ℝ} {F : ℂ → ℂ} {K : ℝ},
    Convex ℝ B →
    (∀ x ∈ B, ∀ a : ℝ, x + a • z ∈ B) →
    Representatives B g z D →
    (∀ x ∈ B, ∀ y ∈ B, ‖y - x‖ ≤ r * ‖z‖ → g y - g x ≤ 1) →
    ContinuousOn g B → 0 < ‖z‖ → D = c*‖z‖ → 0 ≤ K →
    (∀ u ∈ B, ∀ t : ℝ, dist (F u) (F (u+t • z)) ≤ K * (|t| * ‖z‖)) →
    (∀ u ∈ B, ∀ v ∈ B, g u = g v → F u = F v) →
    ∀ x ∈ B, ∀ y ∈ B, ⟪y - x, z⟫ = 0 →
    dist (F x) (F y) ≤ K * (D * Real.sqrt (1-r^2) / r) *
      (C + ε)

/-- The exact least uniform coefficient. The upper theorem also
applies to every real inner product space and every pseudometric target. -/
theorem sharp_winding_coefficient : IsLeast {C | WindingCoefficient C} (√3/2) := by
  constructor
  · exact fun _ hε => winding_asymptotic (E:=ℂ) (Y:=ℂ) hε
  · intro C hC
    by_contra! h
    obtain ⟨M,hCM,hM⟩ := exists_between h
    have hev := (show WindingCoefficient C from hC) (M-C) (sub_pos.mpr hCM)
    obtain ⟨r₀,hr₀,hw⟩ := mem_nhdsLT_iff_exists_Ioo_subset.mp hev
    obtain ⟨a,β,ha,hD,hβ,_,_,_,hr,hl,hm⟩ := cyl_uniform_sharp hM hr₀
    have hstep : ∀ x ∈ flatBox a, ∀ y ∈ flatBox a, ‖y-x‖ ≤ cylLength β * 1 →
        flatLift β y - flatLift β x ≤ 1 := by simpa using flat_step β a
    have hd : 1 ≤ 2*cylDiameter a := by
      unfold cylDiameter
      rw [← sq_le_sq₀ (by norm_num) (by positivity),mul_pow,Real.sq_sqrt (by positivity)]
      nlinarith
    apply flat_obstruction ha hβ hm
    rw [show M = C + (M-C) by ring]
    exact hw (show cylLength β ∈ Ioo r₀ 1 from ⟨hr,hl⟩)
      (flat_convex a) (flat_line a) (flat_reps β a) hstep (flat_cont β a)
      (by simp) hD (by simp) hd (by simpa using hl.le)
      (show 0 ≤ cylLip β by unfold cylLip; positivity) (flat_lip β a) (flat_factor β a)

/-- The exact least fixed-ratio coefficient when c > 1/2. -/
theorem sharp_ratio_coefficient {c : ℝ} (hc : 1/2 < c) :
    IsLeast {C | RatioCoefficient c C} (√(1-1/(4*c^2))) := by
  constructor
  · exact fun _ hε => fixed_ratio_asymptotic (E:=ℂ) (Y:=ℂ) hc.le hε
  · intro C hC
    by_contra! h
    obtain ⟨M,hCM,hM⟩ := exists_between h
    have hev := (show RatioCoefficient c C from hC) (M-C) (sub_pos.mpr hCM)
    obtain ⟨r₀,hr₀,hw⟩ := mem_nhdsLT_iff_exists_Ioo_subset.mp hev
    obtain ⟨a,β,ha,hD,hβ,_,_,_,hr,hl,hm⟩ := cyl_fixed_sharp hc hr₀ hM
    apply flat_obstruction ha hβ hm
    rw [show M = C + (M-C) by ring]
    exact hw (show cylLength β ∈ Ioo r₀ 1 from ⟨hr,hl⟩)
      (flat_convex a) (flat_line a) (flat_reps β a) (flat_step β a) (flat_cont β a)
      (by simp) (by simpa using hD)
      (show 0 ≤ cylLip β by unfold cylLip; positivity) (flat_lip β a) (flat_factor β a)

/-- Coefficients when the diameter to period ratio can grow without bound. -/
def StripCoefficient (C : ℝ) : Prop :=
  ∀ ε : ℝ, 0 < ε →
    ∀ᶠ r : ℝ in 𝓝[<] 1,
    ∀ {B : Set ℂ} {g : ℂ → ℝ} {z : ℂ} {D : ℝ} {F : ℂ → ℂ} {K : ℝ},
    Convex ℝ B →
    (∀ x ∈ B, ∀ a : ℝ, x + a • z ∈ B) →
    Representatives B g z D →
    (∀ x ∈ B, ∀ y ∈ B, ‖y - x‖ ≤ r * ‖z‖ → g y - g x ≤ 1) →
    ContinuousOn g B → 0 < ‖z‖ → 0 < D → 0 ≤ K →
    (∀ u ∈ B, ∀ t : ℝ, dist (F u) (F (u+t • z)) ≤ K * (|t| * ‖z‖)) →
    (∀ u ∈ B, ∀ v ∈ B, g u = g v → F u = F v) →
    ∀ x ∈ B, ∀ y ∈ B, ⟪y - x, z⟫ = 0 →
    dist (F x) (F y) ≤ K * (D * Real.sqrt (1-r^2) / r) *
      (C + ε)

/-- All positive diameters together require leading coefficient one. -/
theorem sharp_unrestricted_coefficient : IsLeast {C | StripCoefficient C} 1 := by
  constructor
  · intro ε hε
    filter_upwards [Ioo_mem_nhdsLT (show (0:ℝ)<1 by norm_num)] with r hr
    intro B g z D F K hB line reps step cont hz hD hK lip factor x hx y hy hxy
    have hr0 : 0 < r := hr.1
    obtain ⟨t,ht,he⟩ := match_shift hB line reps step cont hz hr0 hr.2 hD hx hy hxy
    rw [← factor _ (line x hx t) _ hy he]
    refine (lip x hx t).trans ?_
    exact (mul_le_mul_of_nonneg_left ht hK).trans
      (le_mul_of_one_le_right (by positivity) (le_add_of_nonneg_right hε.le))
  · intro C hC
    by_contra! h
    obtain ⟨M,hCM,hM⟩ := exists_between h
    have hev := (show StripCoefficient C from hC) (M-C) (sub_pos.mpr hCM)
    obtain ⟨r₀,hr₀,hw⟩ := mem_nhdsLT_iff_exists_Ioo_subset.mp hev
    obtain ⟨a,β,ha,hβ,_,_,_,hr,hl,hm⟩ := cyl_unrestricted_sharp hM hr₀
    apply flat_obstruction ha hβ hm
    rw [show M = C + (M-C) by ring]
    exact hw (show cylLength β ∈ Ioo r₀ 1 from ⟨hr,hl⟩)
      (flat_convex a) (flat_line a) (flat_reps β a) (flat_step β a) (flat_cont β a)
      (by simp) (by unfold cylDiameter; positivity)
      (show 0 ≤ cylLip β by unfold cylLip; positivity) (flat_lip β a) (flat_factor β a)

end
end PhaseScan

#print axioms PhaseScan.plane_cyl_metric
#print axioms PhaseScan.sharp_winding_coefficient
#print axioms PhaseScan.sharp_ratio_coefficient
#print axioms PhaseScan.sharp_unrestricted_coefficient
