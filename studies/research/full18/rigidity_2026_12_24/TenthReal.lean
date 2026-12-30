import TenthReference

/-! The three rotors may include flat and unit-index slots among the
alternative scanners. Their boundary is negligible among generators. -/
noncomputable section
open Set Filter Topology
namespace Wedge.Tenth
open Wedge.AnalyticOptics Wedge.AnalyticOptics.Record Wedge.Sampling
open Wedge.GlobalReduction Wedge.Specialization Wedge.Candidates
open Wedge.Readout Wedge.Identification Wedge.Readout.RealClock
set_option maxHeartbeats 1800000

theorem thinPlane (j : Fin 18) (c : ℝ) : IsMeagre {x : Parameters | x j = c} := by
  apply small_closed (isClosed_eq (continuous_apply j) continuous_const)
  apply eq_empty_iff_forall_notMem.mpr
  intro x hx
  have e : x j = c := interior_subset (s := {x : Parameters | x j = c}) hx
  let f (t : ℝ) : Parameters := fun i => x i + t
  have ct : Continuous f := continuous_pi fun _ => continuous_const.add continuous_id
  have z : f 0 = x := by funext i; exact add_zero _
  have h : ∀ᶠ t in 𝓝 (0:ℝ), (f t) j = c :=
    ct.continuousAt.eventually (show {x : Parameters | x j = c} ∈ 𝓝 (f 0)
      by rw [z]; exact mem_interior_iff_mem_nhds.mp hx)
  obtain ⟨d,pos,b⟩ := Metric.mem_nhds_iff.mp h
  have t : d/2 ∈ Metric.ball (0:ℝ) d := by
    rw [Metric.mem_ball, Real.dist_eq,sub_zero,abs_of_pos (by positivity)]
    linarith
  have eq : x j + d/2 = c := b t
  linarith

theorem strictBeam {x : Parameters} (d : x ∈ domain17) :
    ValidBeam (scanner.beam x) ((unpack x).rotor 0).glass := by
  have st : (initial x).Strict := by
    have h := (d.strict 0).v₁
    simpa only [clock20,Fin.val_zero,Nat.cast_zero,zero_div,initial] using h
  let a := initial x
  refine ⟨Real.sqrt_pos.mpr st.incident,StageInput.Hpos _ st,st.index,?_,?_⟩
  · change Real.sqrt a.air * Real.sqrt a.air + Wedge.Terminal.dot a.q a.q = 1
    rw [← pow_two,Real.sq_sqrt st.incident.le,StageInput.air]
    ring
  · change a.H * a.H + Wedge.Terminal.dot a.q a.q = a.n * a.n
    rw [StageInput.Hsquare a st]
    ring

theorem positiveFace (r : Record.Rotor) (p : 0 < r.wedge) (h : nonnegative r.wedge) :
    (Wedge.Readout.face december r).1 ≠ 0 ∨ (Wedge.Readout.face december r).2 ≠ 0 := by
  have t : Real.tan r.wedge ≠ 0 :=
    (Real.tan_pos_of_pos_of_lt_pi_div_two p (nonnegativeInside h).2).ne'
  by_contra bad
  have bad := not_or.mp bad
  have bad := And.intro (not_not.mp bad.1) (not_not.mp bad.2)
  have c := (mul_eq_zero.mp (show Real.tan r.wedge * Real.cos r.phase = 0 from bad.1)).resolve_left t
  have s := (mul_eq_zero.mp (show Real.tan r.wedge * Real.sin r.phase = 0 from bad.2)).resolve_left t
  have e := Real.sin_sq_add_cos_sq r.phase
  rw [s,c] at e
  norm_num at e

#print axioms thinPlane
#print axioms strictBeam
#print axioms positiveFace
end Wedge.Tenth
