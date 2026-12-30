import PhysicalFoldAxial
import Mathlib.Tactic.Module
noncomputable section
open Filter Topology
namespace Wedge.Fold.Physical
open Wedge.AnalyticOptics Wedge.Terminal
set_option maxHeartbeats 2200000

def increment (n : ℝ) (x u : Plane) := u.1 • (n⁻¹ • x - push n x u)

theorem stage_second (a : ℝ → StageInput) (n l : ℝ) (n0 : 0 < n)
    (hn : ∀ e, (a e).n = n) (hl : ∀ e, (a e).ell = l)
    {p x u r y v : Plane}
    (dp : Second (fun e => (a e).p) spot0 p r)
    (dq : Second (fun e => (a e).q) 0 x y)
    (du : Second (fun e => (a e).u) 0 u v) :
    Second (fun e => (a e).Q) 0 (push n x u) (push n y v) ∧
    Second (fun e => (a e).y) spot0 (drift n l p x u)
      (drift n l r y v + increment n x u) := by
  obtain ⟨hh,hz,dH,dZ⟩ := axial_roots a n0 hn dq.val du.val dq.deriv du.deriv
  have dQ : Second (fun e => (a e).Q) 0 (push n x u) (push n y v) := by
    have h := dq.advance du (dH.fun_sub dZ)
    simp only [hh,hz,sub_zero,zero_smul,add_zero] at h
    exact h
  have dr : Second (fun e => (a e).r) 0 (n⁻¹ • x) (n⁻¹ • y) := by
    have h := dq.inside dH (by rw [hh]; exact n0.ne')
    rw [hh] at h
    exact h
  have dw : Second (fun e => inside (a e).Q (a e).Z) 0 (push n x u) (push n y v) := by
    have h := dQ.inside dZ (by rw [hz]; exact one_ne_zero)
    simp only [hz,inv_one,one_smul] at h
    exact h
  obtain ⟨ht,dt⟩ := axial_height a dp.val dr.val du.val dp.deriv dr.deriv du.deriv
  have dl : HasDerivAt (fun e => (a e).innerLength) u.1 0 := by
    have h := (hasDerivAt_const (0:ℝ) (3:ℝ)).fun_add dt
    rw [zero_add] at h
    exact h
  have do' : HasDerivAt (fun e => (a e).outerLength) (-u.1) 0 := by
    simp only [StageInput.outerLength,hl]
    simpa only [zero_sub] using (hasDerivAt_const (0:ℝ) l).fun_sub dt
  have z₁ : (a 0).innerLength = 3 := by simp [StageInput.innerLength,ht]
  have z₂ : (a 0).outerLength = l := by simp [StageInput.outerLength,hl,ht]
  refine ⟨dQ,?_⟩
  have b := (dp.advance dr dl).advance dw do'
  rw [z₁,z₂,smul_smul,← div_eq_mul_inv] at b
  have sum : r + ((3:ℝ) • n⁻¹ • y + u.1 • n⁻¹ • x) +
      (l • push n y v + -u.1 • push n x u) = drift n l r y v + increment n x u := by
    unfold drift increment
    rw [div_eq_mul_inv]
    module
  rw [sum] at b
  exact b

#print axioms stage_second
end Wedge.Fold.Physical
