import Launch

/-! Scope test on the emerging direction, independent of a screen calibration. -/
namespace PhaseScan
open Real Set
noncomputable section

def lastMomentum (a b c : Glass) (x : BeamState) (t : Motor) : XY :=
  (c.trace (b.trace (a.trace x t.1) t.2.1) t.2.2).q

theorem field_below_45 {a b c : Glass} {x : BeamState} (h : Hardware a b c x)
    (t : Motor) {θ : ℝ} (hp : 0 ≤ θ) (ht : θ ≤ π/2)
    (angle : len (lastMomentum a b c x t) = sin θ) : θ < π/4 := by
  have k : len (lastMomentum a b c x t) ≤ 0.6935 :=
    (snell_prior h.ha h.hb h.hc h.hx t).2.2.2.2.2
  rw [angle] at k
  by_contra! bad
  have hp' := Real.pi_pos
  have s : sin (π/4) ≤ sin θ :=
    Real.strictMonoOn_sin.monotoneOn ⟨by linarith,by linarith⟩ ⟨by linarith,ht⟩ bad
  rw [Real.sin_pi_div_four] at s
  nlinarith only [k,s,Real.sq_sqrt (show (0:ℝ) ≤ 2 by norm_num),Real.sqrt_nonneg 2]

theorem field_excludes_72 {a b c : Glass} {x : BeamState} (h : Hardware a b c x)
    (t : Motor) : len (lastMomentum a b c x t) ≠ sin (72*π/180) := by
  intro he
  have πp := Real.pi_pos
  have h' := field_below_45 h t (by positivity) (by linarith) he
  linarith

end
end PhaseScan

#print axioms PhaseScan.field_below_45
#print axioms PhaseScan.field_excludes_72
