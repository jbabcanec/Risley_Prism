import OvalSupport

/-!
Use the scalar representation and rounded derivative estimates in hull.md.
This module differentiates the screen formula, proves both orientation signs
and applies oval_supported. The scalar optical identities and bounds are
explicit assumptions, independently of this geometric argument.
-/

namespace PhaseScan
open Real

private theorem product_bound {x y a b : ℝ} (hx : |x| ≤ a) (hy : |y| ≤ b) :
    -(a*b) ≤ x*y ∧ x*y ≤ a*b := by
  apply abs_le.mp
  rw [abs_mul]
  exact mul_le_mul hx hy (abs_nonneg _) ((abs_nonneg x).trans hx)

theorem rounded_oval_signs {g gp gpp jp jpp c s : ℝ}
    (hg : 0.819 ≤ g) (hgp : |gp| ≤ 0.217) (hgpp : |gpp| ≤ 0.236)
    (hjp : |jp| ≤ 0.739) (hjpp : |jpp| ≤ 0.787)
    (hc : |c| ≤ 0.05) (hs : |s| ≤ 0.05) :
    0 < g+jp*s ∧
    0 < (gp+jp*c)*(2*gp+jpp*s) - (g+jp*s)*(gpp-g+jpp*c) := by
  have h1 := product_bound hjp hc
  have h2 := product_bound hjp hs
  have h3 := product_bound hjpp hc
  have h4 := product_bound hjpp hs
  have hab : |gp+jp*c| ≤ 0.255 := by
    rw [abs_le]
    constructor <;> linarith only [abs_le.mp hgp,h1]
  have hdb : |2*gp+jpp*s| ≤ 0.474 := by
    rw [abs_le]
    constructor <;> linarith only [abs_le.mp hgp,h4]
  have hb : 0.78 ≤ g+jp*s := by linarith only [hg,h2]
  have hd : 0.54 ≤ -(gpp-g+jpp*c) := by linarith only [hg,abs_le.mp hgpp,h3]
  have hm := mul_le_mul hb hd (by norm_num) (by linarith only [hb])
  constructor
  · linarith only [hb]
  · linarith only [hm, product_bound hab hdb]

variable {T : Type*} {trace : T → ℝ × ℝ}

structure OvalGains (trace : T → ℝ × ℝ) where
  ox : ℝ
  oy : ℝ
  scale : ℝ
  scale_pos : 0 < scale
  qx : ℝ
  qy : ℝ
  qbound : qx^2+qy^2 ≤ (0.05 : ℝ)^2
  g : ℝ → ℝ
  gp : ℝ → ℝ
  gpp : ℝ → ℝ
  j : ℝ → ℝ
  jp : ℝ → ℝ
  jpp : ℝ → ℝ
  pg : ∀ t, g (t+2*π) = g t
  pj : ∀ t, j (t+2*π) = j t
  pgp : ∀ t, gp (t+2*π) = gp t
  pjp : ∀ t, jp (t+2*π) = jp t
  dg : ∀ t, HasDerivAt g (gp t) t
  dj : ∀ t, HasDerivAt j (jp t) t
  dgp : ∀ t, HasDerivAt gp (gpp t) t
  djp : ∀ t, HasDerivAt jp (jpp t) t
  hg : ∀ t, 0.819 ≤ g t
  hgp : ∀ t, |gp t| ≤ 0.217
  hgpp : ∀ t, |gpp t| ≤ 0.236
  hjp : ∀ t, |jp t| ≤ 0.739
  hjpp : ∀ t, |jpp t| ≤ 0.787
  parametrized : ∀ i, ∃ t : ℝ, 0 ≤ t ∧ t ≤ 2*π ∧
    trace i = (ox+scale*(g t*cos t+j t*qx),oy+scale*(g t*sin t+j t*qy))

noncomputable def OvalGains.data (w : OvalGains trace) : OvalData trace := by
  let c := fun t => w.qx*cos t + w.qy*sin t
  let s := fun t => w.qy*cos t - w.qx*sin t
  have dc (t : ℝ) : HasDerivAt c (s t) t := by
    have h := ((hasDerivAt_cos t).const_mul w.qx).add ((hasDerivAt_sin t).const_mul w.qy)
    rw [show s t = w.qx*(-sin t)+w.qy*cos t by dsimp [s]; ring]
    exact h
  have ds (t : ℝ) : HasDerivAt s (-c t) t := by
    have h := ((hasDerivAt_cos t).const_mul w.qy).sub ((hasDerivAt_sin t).const_mul w.qx)
    rw [show -c t = w.qy*(-sin t)-w.qx*cos t by dsimp [c]; ring]
    exact h
  have signs (t : ℝ) := by
    have eq : (c t)^2+(s t)^2 = (w.qx^2+w.qy^2)*(cos t^2+sin t^2) := by dsimp [c,s]; ring
    rw [cos_sq_add_sin_sq,mul_one] at eq
    have hc : |c t| ≤ 0.05 := by
      rw [abs_le]
      constructor <;> nlinarith only [eq,w.qbound,sq_nonneg (s t)]
    have hs : |s t| ≤ 0.05 := by
      rw [abs_le]
      constructor <;> nlinarith only [eq,w.qbound,sq_nonneg (c t)]
    exact rounded_oval_signs (w.hg t) (w.hgp t) (w.hgpp t) (w.hjp t) (w.hjpp t) hc hs
  refine {
    x := fun t => w.ox+w.scale*(w.g t*cos t+w.j t*w.qx)
    y := fun t => w.oy+w.scale*(w.g t*sin t+w.j t*w.qy)
    a := fun t => w.scale*(w.gp t+w.jp t*c t)
    b := fun t => w.scale*(w.g t+w.jp t*s t)
    c := fun t => w.scale*(w.gpp t-w.g t+w.jpp t*c t)
    d := fun t => w.scale*(2*w.gp t+w.jpp t*s t)
    px := fun t => by rw [w.pg,w.pj,cos_add_two_pi]
    py := fun t => by rw [w.pg,w.pj,sin_add_two_pi]
    pa := fun t => by dsimp [c]; rw [w.pgp,w.pjp,cos_add_two_pi,sin_add_two_pi]
    pb := fun t => by dsimp [s]; rw [w.pg,w.pjp,cos_add_two_pi,sin_add_two_pi]
    dx := ?_
    dy := ?_
    da := ?_
    db := ?_
    tangent := fun t => mul_pos w.scale_pos (signs t).1
    curvature := ?_
    parametrized := w.parametrized }
  · intro t
    have h := ((((w.dg t).mul (hasDerivAt_cos t)).add
      ((w.dj t).mul_const w.qx)).const_mul w.scale).const_add w.ox
    convert h using 1 <;> try rfl
    dsimp [c,s]
    linarith only [congrArg (fun z : ℝ => w.scale*w.jp t*w.qx*z) (cos_sq_add_sin_sq t)]
  · intro t
    have h := ((((w.dg t).mul (hasDerivAt_sin t)).add
      ((w.dj t).mul_const w.qy)).const_mul w.scale).const_add w.oy
    convert h using 1 <;> try rfl
    dsimp [c,s]
    linarith only [congrArg (fun z : ℝ => w.scale*w.jp t*w.qy*z) (cos_sq_add_sin_sq t)]
  · intro t
    have h := ((w.dgp t).add ((w.djp t).mul (dc t))).const_mul w.scale
    convert h using 1 <;> try rfl
    ring
  · intro t
    have h := ((w.dg t).add ((w.djp t).mul (ds t))).const_mul w.scale
    convert h using 1 <;> try rfl
    ring
  · intro t
    linarith only [mul_pos (sq_pos_of_pos w.scale_pos) (signs t).2]

theorem oval_gains_supported (w : OvalGains trace) :
    ∀ t, ∃ u v : ℝ, u^2+v^2=1 ∧
    ∀ s, (trace s).1*u+(trace s).2*v ≤ (trace t).1*u+(trace t).2*v :=
  oval_supported w.data

end PhaseScan

#print axioms PhaseScan.rounded_oval_signs
#print axioms PhaseScan.oval_gains_supported
