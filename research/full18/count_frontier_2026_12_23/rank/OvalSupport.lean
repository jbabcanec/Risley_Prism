import Mathlib.Analysis.SpecialFunctions.Trigonometric.ArctanDeriv
import Mathlib.Analysis.Calculus.Deriv.MeanValue
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring

/-!
A periodic plane curve has global supporting lines if its velocity has a
positive tangential component in the rotating frame and its signed curvature
numerator is positive. Any subset inherits the supporting lines. Coordinates
may include an arbitrary translation. Positive scaling preserves both signs.
-/

namespace PhaseScan
open Real

variable {T : Type*} {trace : T → ℝ × ℝ}

structure OvalData (trace : T → ℝ × ℝ) where
  x : ℝ → ℝ
  y : ℝ → ℝ
  a : ℝ → ℝ
  b : ℝ → ℝ
  c : ℝ → ℝ
  d : ℝ → ℝ
  px : ∀ t, x (t+2*π) = x t
  py : ∀ t, y (t+2*π) = y t
  pa : ∀ t, a (t+2*π) = a t
  pb : ∀ t, b (t+2*π) = b t
  dx : ∀ t, HasDerivAt x (a t*cos t-b t*sin t) t
  dy : ∀ t, HasDerivAt y (a t*sin t+b t*cos t) t
  da : ∀ t, HasDerivAt a (c t+b t) t
  db : ∀ t, HasDerivAt b (d t-a t) t
  tangent : ∀ t, 0 < b t
  curvature : ∀ t, 0 < a t*d t-b t*c t
  parametrized : ∀ i, ∃ t : ℝ, 0 ≤ t ∧ t ≤ 2*π ∧ trace i = (x t,y t)

namespace OvalData
variable (w : OvalData trace)

private noncomputable def angle (t : ℝ) := t - arctan (w.a t / w.b t)

private theorem angle_period (t : ℝ) : w.angle (t + 2*π) = w.angle t + 2*π := by
  unfold angle
  rw [w.pa, w.pb]
  ring

private theorem angle_deriv (t : ℝ) :
    HasDerivAt w.angle ((w.a t*w.d t-w.b t*w.c t) / ((w.a t)^2+(w.b t)^2)) t := by
  have hb := w.tangent t
  have hd := ((w.da t).div (w.db t) hb.ne').arctan
  have h := (hasDerivAt_id' t).sub hd
  have den : 0 < (w.a t)^2+(w.b t)^2 :=
    add_pos_of_nonneg_of_pos (sq_nonneg _) (sq_pos_of_pos hb)
  have he : (w.a t*w.d t-w.b t*w.c t) / ((w.a t)^2+(w.b t)^2) =
      1 - 1 / (1 + (w.a t / w.b t)^2) *
        (((w.c t+w.b t)*w.b t-w.a t*(w.d t-w.a t)) / (w.b t)^2) := by
    have aux : 0 < 1 + (w.a t / w.b t)^2 := add_pos_of_pos_of_nonneg one_pos (sq_nonneg _)
    field_simp
    ring
  rw [he]
  exact h

private theorem angle_monotone : Monotone w.angle := by
  apply monotone_of_deriv_nonneg (fun t => (w.angle_deriv t).differentiableAt)
  intro t
  rw [(w.angle_deriv t).deriv]
  exact div_nonneg (w.curvature t).le (add_nonneg (sq_nonneg _) (sq_nonneg _))

private noncomputable def proj (t s : ℝ) := w.x s*cos (w.angle t)+w.y s*sin (w.angle t)

private theorem proj_period (t s : ℝ) : w.proj t (s+2*π) = w.proj t s := by
  unfold proj
  rw [w.px,w.py]

private theorem proj_deriv (t s : ℝ) :
    HasDerivAt (w.proj t) (-(w.b s / cos (arctan (w.a s / w.b s))) *
      sin (w.angle s - w.angle t)) s := by
  have hb := w.tangent s
  have hc := cos_arctan_pos (w.a s / w.b s)
  have h := tan_arctan (w.a s / w.b s)
  rw [tan_eq_sin_div_cos] at h
  have he := (div_eq_iff hc.ne').mp h
  have hp := ((w.dx s).mul_const (cos (w.angle t))).add ((w.dy s).mul_const (sin (w.angle t)))
  have eq : -(w.b s / cos (arctan (w.a s / w.b s))) * sin (w.angle s - w.angle t) =
      (w.a s*cos s-w.b s*sin s)*cos (w.angle t) + (w.a s*sin s+w.b s*cos s)*sin (w.angle t) := by
    rw [sin_sub, show w.angle s = s-arctan (w.a s / w.b s) from rfl, sin_sub, cos_sub, he]
    field_simp
    ring
  rw [eq]
  exact hp

private theorem support_on_period (t s : ℝ) (ht : t ≤ s) (hs : s ≤ t+2*π) :
    w.proj t s ≤ w.proj t t := by
  have hm := w.angle_monotone
  have hdiff : Differentiable ℝ (w.proj t) := fun u => (w.proj_deriv t u).differentiableAt
  have hpos (u : ℝ) : 0 < w.b u / cos (arctan (w.a u / w.b u)) :=
    div_pos (w.tangent u) (cos_arctan_pos _)
  by_cases h : w.angle s - w.angle t ≤ π
  · have anti : AntitoneOn (w.proj t) (Set.Icc t s) := by
      apply antitoneOn_of_deriv_nonpos (convex_Icc t s) hdiff.continuous.continuousOn
        hdiff.differentiableOn
      intro u hu
      obtain ⟨hu1,hu2⟩ := Set.mem_Icc.mp (interior_subset hu)
      rw [(w.proj_deriv t u).deriv]
      apply mul_nonpos_of_nonpos_of_nonneg (neg_nonpos.mpr (hpos u).le)
      exact sin_nonneg_of_nonneg_of_le_pi (sub_nonneg.mpr (hm hu1))
        (by linarith only [hm hu2,h])
    exact anti (Set.left_mem_Icc.mpr ht) (Set.right_mem_Icc.mpr ht) ht
  · have mono : MonotoneOn (w.proj t) (Set.Icc s (t+2*π)) := by
      apply monotoneOn_of_deriv_nonneg (convex_Icc s (t+2*π)) hdiff.continuous.continuousOn
        hdiff.differentiableOn
      intro u hu
      obtain ⟨hu1,hu2⟩ := Set.mem_Icc.mp (interior_subset hu)
      have hh := hm hu2
      rw [w.angle_period] at hh
      have hsine := sin_nonneg_of_nonneg_of_le_pi
        (show 0 ≤ 2*π-(w.angle u-w.angle t) by linarith only [hh])
        (by linarith only [hm hu1,h])
      rw [(w.proj_deriv t u).deriv]
      apply mul_nonneg_of_nonpos_of_nonpos (neg_nonpos.mpr (hpos u).le)
      rw [show w.angle u-w.angle t = -(2*π-(w.angle u-w.angle t))+2*π by ring,
        sin_add_two_pi,sin_neg]
      exact neg_nonpos.mpr hsine
    have he := mono (Set.left_mem_Icc.mpr hs) (Set.right_mem_Icc.mpr hs) hs
    rwa [w.proj_period] at he

end OvalData

theorem oval_supported (w : OvalData trace) :
    ∀ t, ∃ u v : ℝ, u^2+v^2=1 ∧
    ∀ s, (trace s).1*u+(trace s).2*v ≤ (trace t).1*u+(trace t).2*v := by
  intro i
  obtain ⟨t,ht0,ht1,hi⟩ := w.parametrized i
  refine ⟨cos (w.angle t),sin (w.angle t),cos_sq_add_sin_sq _,?_⟩
  intro j
  obtain ⟨s,hs0,hs1,hj⟩ := w.parametrized j
  rw [hi,hj]
  change w.proj t s ≤ w.proj t t
  by_cases h : t ≤ s
  · exact w.support_on_period t s h (by linarith only [ht0,hs1])
  · have g := w.support_on_period t (s+2*π) (by linarith only [ht1,hs0])
      (by linarith only [h])
    rwa [w.proj_period] at g

end PhaseScan

#print axioms PhaseScan.oval_supported
