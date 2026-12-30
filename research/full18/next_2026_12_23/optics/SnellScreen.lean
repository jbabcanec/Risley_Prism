import SnellRay
import Mathlib.Tactic.LinearCombination

/- Rationalization is done at nonzero axial momenta. No division by the
   slope or index contrast enters the proof of the screen identity. -/
namespace PhaseScan
open Real
noncomputable section
variable {o : Optic}

private theorem reciprocal_change {x y d : ℝ} (hx : 0 < x) (hy : 0 < y)
    (he : y^2-x^2 = d) (v : ℝ) :
    v/x = v/y + d*(v/(x*y*(x+y))) := by
  rw [← he]
  have hp : 0 < x+y := add_pos hx hy
  field_simp
  ring

private theorem medium_change (p : o.Prior) {m : ℝ} (hm : 1 ≤ m) (t v : ℝ) :
    v/o.Z m t = v/o.H m + o.b t*(2*o.c t+o.b t)*(v/o.D m t) := by
  have hz : 0 < o.Z m t := by linarith only [(snell_margins p).Zlo m hm t]
  have hh : 0 < o.H m := by linarith only [(snell_margins p).Hlo m hm]
  apply reciprocal_change hz hh
  have hs : o.H m ^ 2 = m^2-(o.qx^2+o.qy^2) :=
    Real.sq_sqrt (by nlinarith only [hm,p.qle])
  rw [hs, snell_transmitted_sq p hm, snell_transverse_change]
  ring

private def V (o : Optic) (t : ℝ) :=
  o.w t/o.Z 1 t + o.w₂/o.Z o.m₂ t + o.w₃/o.Z o.m₃ t

private def U (o : Optic) := 1/o.H 1 + o.w₂/o.H o.m₂ + o.w₃/o.H o.m₃

private def R (o : Optic) (t : ℝ) :=
  o.w t/o.D 1 t + o.w₂/o.D o.m₂ t + o.w₃/o.D o.m₃ t

private theorem air_weight (p : o.Prior) (t : ℝ) :
    o.A*o.w t = o.A-o.r*o.L t := by
  have ha : 0 < o.A := by linarith only [p.Ale]
  unfold Optic.w
  field_simp

private theorem sum_change (p : o.Prior) (t : ℝ) :
    o.A*V o t = o.A*U o - o.r*o.L t/o.H 1 +
      o.A*o.b t*(2*o.c t+o.b t)*R o t := by
  unfold V U R
  rw [medium_change p (le_refl 1),medium_change p p.m₂lo,medium_change p p.m₃lo]
  have ha := congrArg (fun w => w / o.H 1) (air_weight p t)
  linear_combination ha

private theorem glass_change (p : o.Prior) (t : ℝ) :
    o.r*o.L t/o.h - o.r*o.L t/o.H 1 =
      -(o.A*o.r*(o.n-1)) * (o.L t*(o.n+1)/(o.A*o.h*o.H 1*(o.h+o.H 1))) := by
  have ha : 0 < o.A := by linarith only [p.Ale]
  have hh : 0 < o.h := by linarith only [(snell_margins p).hlo]
  have hz : 0 < o.H 1 := by linarith only [(snell_margins p).Hlo 1 le_rfl]
  have h₁ : o.h ^ 2 = o.n^2-(o.qx^2+o.qy^2) :=
    Real.sq_sqrt (by nlinarith only [p.qle,p.npos])
  have h₂ : o.H 1 ^ 2 = 1^2-(o.qx^2+o.qy^2) :=
    Real.sq_sqrt (by linarith only [p.qle])
  have he : o.H 1 ^ 2 - o.h ^ 2 = 1-o.n^2 := by linarith only [h₁,h₂]
  rw [reciprocal_change hh hz he]
  have hp := add_pos hh hz
  field_simp
  ring

private theorem flight_raw (p : o.Prior) (t x q a : ℝ) :
    o.flight t x q a = x + o.r*o.L t*q/o.h + (q+o.b t*a)*(o.A*V o t) := by
  have hz (m : ℝ) : o.outgoingZ m t = o.Z m t := by
    unfold Optic.outgoingZ Optic.Z
    rw [snell_outgoing,snell_outgoing]
  unfold Optic.flight V
  rw [snell_depth p, snell_axial p, hz, hz, snell_outgoing]
  have hw := congrArg (fun w => (q+o.b t*a)*w/o.Z 1 t) (air_weight p t)
  linear_combination -hw

theorem snell_flight (p : o.Prior) (t x q a : ℝ) :
    o.flight t x q a = o.flat x q + o.scale*(o.g t*a+o.j t*q) := by
  have hflat : o.flat x q = x + o.A*q*U o := by unfold Optic.flat U; ring
  rw [flight_raw p,hflat]
  change _ = _ + o.A*o.r*(o.n-1) * (o.K t*V o t*a +
    (o.K t*(2*o.c t+o.b t)*R o t - o.L t*(o.n+1)/(o.A*o.h*o.H 1*(o.h+o.H 1)))*q)
  have h₁ := congrArg (fun z => q*z) (sum_change p t)
  have h₂ := congrArg (fun z => q*z) (glass_change p t)
  unfold Optic.b at h₁ ⊢
  linear_combination h₁+h₂

theorem snell_screen (p : o.Prior) (t : ℝ) :
    o.screen t =
      (o.flat o.px o.qx + o.scale*(o.g t*cos t+o.j t*o.qx),
       o.flat o.py o.qy + o.scale*(o.g t*sin t+o.j t*o.qy)) :=
  Prod.ext (snell_flight p _ _ _ _) (snell_flight p _ _ _ _)

theorem snell_parametrized (p : o.Prior) {T : Type*} (phase : T → ℝ) :
    ∀ i, ∃ t : ℝ, 0 ≤ t ∧ t ≤ 2*π ∧
      o.screen (phase i) =
        (o.flat o.px o.qx + o.scale*(o.g t*cos t+o.j t*o.qx),
         o.flat o.py o.qy + o.scale*(o.g t*sin t+o.j t*o.qy)) := by
  intro i
  obtain ⟨k,hk,_⟩ := existsUnique_sub_zsmul_mem_Ico Real.two_pi_pos (phase i) 0
  rw [zsmul_eq_mul,zero_add] at hk
  refine ⟨phase i - k*(2*π),hk.1,hk.2.le,?_⟩
  rw [← snell_screen p]
  simp only [Optic.screen,Optic.flight,Optic.outgoingZ,Optic.outgoing,Optic.depth,
    Optic.kick,Optic.S,Optic.I,Optic.c,cos_sub_int_mul_two_pi,sin_sub_int_mul_two_pi]

end
end PhaseScan

#print axioms PhaseScan.snell_flight
#print axioms PhaseScan.snell_screen
#print axioms PhaseScan.snell_parametrized
