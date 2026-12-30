import SnellMargins

/- The transmitted branch of the exact vector model. The entrance point
   is recovered from the intersection p with the nominal plane 3 mm ahead.
   Validity of a particular traversal (such as a positive air gap) may
   restrict the observed angles. The identity holds on the whole extension. -/
namespace PhaseScan
open Real
noncomputable section
namespace Optic
variable (o : Optic)

def kick (t : ℝ) := (o.n^2-1)/(o.I t+o.S t)
def depth (t : ℝ) := o.h*(3+o.r*((o.px-3*o.qx/o.h)*cos t+
  (o.py-3*o.qy/o.h)*sin t))/o.I t
def outgoing (t q a : ℝ) := q + o.kick t * (o.r*a)
def outgoingZ (m t : ℝ) := √(m^2 -
  (o.outgoing t o.qx (cos t)^2 + o.outgoing t o.qy (sin t)^2))

/-- Flight from the active entrance to the screen. Air distances are aggregated,
    with the exit-plane shift counted once. Flat plates keep transverse momentum. -/
def flight (t x q a : ℝ) :=
  x - 3*q/o.h + o.depth t*q/o.h +
  (3+o.A-o.depth t)*o.outgoing t q a/(o.h-o.kick t) +
  o.A*o.w₂*o.outgoing t q a/o.outgoingZ o.m₂ t +
  o.A*o.w₃*o.outgoing t q a/o.outgoingZ o.m₃ t

def screen (t : ℝ) :=
  (o.flight t o.px o.qx (cos t),o.flight t o.py o.qy (sin t))

def flat (x q : ℝ) :=
  x + o.A*q/o.H 1 + o.A*o.w₂*q/o.H o.m₂ + o.A*o.w₃*q/o.H o.m₃

def scale := o.A*o.r*(o.n-1)

end Optic

variable {o : Optic}

theorem snell_scale_pos (p : o.Prior) : 0 < o.scale :=
  mul_pos (mul_pos (by linarith only [p.Ale]) p.rpos) (sub_pos.mpr p.npos)

theorem snell_kick (o : Optic) (t : ℝ) : o.kick t = (o.n-1)*o.K t := by
  unfold Optic.kick Optic.K
  ring

theorem snell_outgoing (o : Optic) (t q a : ℝ) :
    o.outgoing t q a = q + o.b t*a := by
  unfold Optic.outgoing Optic.b
  rw [snell_kick]
  ring

theorem snell_quadratic (p : o.Prior) (t : ℝ) :
    (1+o.r^2)*o.kick t ^ 2 - 2*o.I t*o.kick t + o.n^2-1 = 0 := by
  have hp : 0 < o.I t+o.S t :=
    add_pos_of_pos_of_nonneg (snell_incidence_pos p t) (Real.sqrt_nonneg _)
  have h1 : (1+o.r^2)*o.kick t = o.I t-o.S t := by
    unfold Optic.kick
    rw [← mul_div_assoc, div_eq_iff hp.ne']
    linarith only [snell_discriminant p t]
  have h2 : o.kick t * (o.I t + o.S t) = o.n^2-1 := by
    exact div_mul_cancel₀ _ hp.ne'
  linarith only [h2,congrArg (fun z => z*o.kick t) h1]

theorem snell_axial (p : o.Prior) (t : ℝ) : o.h - o.kick t = o.Z 1 t := by
  have hb : o.b t = o.r*o.kick t := by rw [snell_kick]; unfold Optic.b; ring
  have hn : 0 ≤ o.n-1 := sub_nonneg.mpr p.npos.le
  have hk : o.kick t ≤ 0.55*1.051 := by
    rw [snell_kick]
    apply mul_le_mul _ ((snell_margins p).Khi t) _ (by norm_num)
    · linarith only [p.nle]
    · linarith only [(snell_margins p).Klo t]
  have hpos : 0 < o.h - o.kick t := by linarith only [(snell_margins p).hlo,hk]
  have hz : 0 ≤ o.Z 1 t := Real.sqrt_nonneg _
  have hs : o.h ^ 2 = o.n^2-(o.qx^2+o.qy^2) :=
    Real.sq_sqrt (by nlinarith only [p.qle,p.npos])
  have hq := snell_quadratic p t
  unfold Optic.I at hq
  have he : (o.h - o.kick t)^2 = o.Z 1 t ^ 2 := by
    rw [snell_transmitted_sq p (le_refl 1), snell_transverse_change, hb]
    linarith only [hs,hq]
  exact (sq_eq_sq₀ hpos.le hz).mp he

theorem snell_depth (p : o.Prior) (t : ℝ) : o.depth t = 3+o.r*o.L t := by
  have hh : 0 < o.h := by linarith only [(snell_margins p).hlo]
  have hi := snell_incidence_pos p t
  have hd : 1-o.r*o.c t/o.h = o.I t/o.h := by
    unfold Optic.I
    field_simp
  unfold Optic.depth Optic.L
  rw [hd]
  field_simp
  unfold Optic.I Optic.c
  ring

end
end PhaseScan

#print axioms PhaseScan.snell_scale_pos
#print axioms PhaseScan.snell_kick
#print axioms PhaseScan.snell_outgoing
#print axioms PhaseScan.snell_quadratic
#print axioms PhaseScan.snell_axial
#print axioms PhaseScan.snell_depth
