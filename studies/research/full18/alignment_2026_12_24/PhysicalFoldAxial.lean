import PhysicalFoldSecond
noncomputable section
open Filter Topology
namespace Wedge.Fold.Physical
open Wedge.AnalyticOptics Wedge.Terminal
set_option maxHeartbeats 1800000

theorem axial_roots (a : ℝ → StageInput) {x u : Plane} {n : ℝ} (n0 : 0 < n)
    (hn : ∀ e, (a e).n = n)
    (q0 : (a 0).q = 0) (u0 : (a 0).u = 0)
    (dq : HasDerivAt (fun e => (a e).q) x 0)
    (du : HasDerivAt (fun e => (a e).u) u 0) :
    (a 0).H = n ∧ (a 0).Z = 1 ∧
    HasDerivAt (fun e => (a e).H) 0 0 ∧ HasDerivAt (fun e => (a e).Z) 0 0 := by
  have k (r : ℝ) := hasDerivAt_const (0:ℝ) r
  have g0 : (a 0).glass = n*n := by simp [StageInput.glass,hn,q0,dot]
  have hh : (a 0).H = n := by rw [StageInput.H,g0,← sq,Real.sqrt_sq n0.le]
  have hd : (a 0).D = 1 := by simp [StageInput.D,u0,dot]
  have hP : (a 0).P = n := by simp [StageInput.P,hh,u0,dot]
  have hc : (a 0).discr = 1 := by simp [StageInput.discr,hP,hd,hn]
  have he : (a 0).E = 1 := by simp [StageInput.E,hc]
  have hz : (a 0).Z = 1 := by simp [StageInput.Z,hh,hP,he,hd]
  have dG : HasDerivAt (fun e => (a e).glass) 0 0 := by
    simp only [StageInput.glass,hn]
    simpa only [sub_zero] using (k (n*n)).fun_sub (axial_dot q0 q0 dq dq)
  have dH : HasDerivAt (fun e => (a e).H) 0 0 := by
    have d := dG.sqrt (by rw [g0]; exact (mul_pos n0 n0).ne')
    rw [zero_div] at d
    exact d
  have dD : HasDerivAt (fun e => (a e).D) 0 0 := by
    simpa only [StageInput.D,add_zero] using (k 1).fun_add (axial_dot u0 u0 du du)
  have dP : HasDerivAt (fun e => (a e).P) 0 0 := by
    simpa only [StageInput.P,sub_zero] using dH.fun_sub (axial_dot u0 q0 du dq)
  have dC : HasDerivAt (fun e => (a e).discr) 0 0 := by
    simp only [StageInput.discr,hn]
    simpa only [zero_mul,mul_zero,add_zero,sub_zero] using
      (dP.fun_mul dP).fun_sub (dD.fun_mul (k (n*n-1)))
  have dE : HasDerivAt (fun e => (a e).E) 0 0 := by
    have d := dC.sqrt (by rw [hc]; exact one_ne_zero)
    rw [zero_div] at d
    exact d
  refine ⟨hh,hz,dH,?_⟩
  have dz := dH.fun_sub ((dP.fun_sub dE).fun_div dD (by rw [hd]; exact one_ne_zero))
  simp only [zero_mul,mul_zero,sub_zero,zero_div] at dz
  exact dz

def spot0 : Plane := (1,0)

theorem axial_height (a : ℝ → StageInput) {x u p : Plane}
    (p0 : (a 0).p = spot0) (r0 : (a 0).r = 0) (u0 : (a 0).u = 0)
    (dp : HasDerivAt (fun e => (a e).p) p 0)
    (dr : HasDerivAt (fun e => (a e).r) x 0)
    (du : HasDerivAt (fun e => (a e).u) u 0) :
    (a 0).t = 0 ∧ HasDerivAt (fun e => (a e).t) u.1 0 := by
  have d : HasDerivAt (fun e => advance (a e).p 3 (a e).r) (p + (3:ℝ) • x) 0 :=
    dp.add (dr.const_smul (3:ℝ))
  have y := dot_deriv du d
  have z := (hasDerivAt_const (0:ℝ) (1:ℝ)).fun_sub (axial_dot u0 r0 du dr)
  have dt := y.fun_div z (by simp [u0,dot])
  refine ⟨by simp [StageInput.t,u0,dot],?_⟩
  simp only [StageInput.t,StageInput.den]
  simpa [p0,u0,r0,dot,advance,spot0] using dt

#print axioms axial_roots
#print axioms axial_height
end Wedge.Fold.Physical
