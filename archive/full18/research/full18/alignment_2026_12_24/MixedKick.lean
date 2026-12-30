import MixedNorm

/-! Under signed equality, two nonparallel exit directions determine
both kicks from the incoming momenta. Accordingly, a second glass
root already belongs to the first quadratic extension. -/
noncomputable section
namespace Wedge.Mixed
open Wedge.Cover Wedge.Flow Wedge.Graph Wedge.LastAxis Wedge.Angular Wedge.Terminal
open Wedge.OpticalDescent Wedge.Radicals Wedge.Ordered Wedge.Impact Wedge.Spatial
local notation "Diff" => Wedge.EulerExponents.Derivation
set_option maxHeartbeats 2400000
set_option maxRecDepth 4500
variable {L : Type} [Field L]

variable {F : Base L} {a b c : Stage L} {τ : L}

theorem kick_out (a : Stage L) (v : L × L) :
    det (out a) v = det a.q v + (a.H-a.Z)*det a.u v := by
  simp only [det,out,advance]
  ring

theorem kick_equal (chain : b.q = out a) (same : out b = scale τ (out c))
    (v : L × L) :
    det (out a) v + (b.H-b.Z)*det b.u v =
      τ*(det c.q v + (c.H-c.Z)*det c.u v) := by
  rw [← chain,← kick_out,← kick_out,same]
  simp only [det,scale]
  ring

theorem kick_cross (s : ExitSlice a F) (ab : det a.u b.u ≠ 0)
    (chain : b.q = out a) (ht : τ*τ=1) (same : out b = scale τ (out c))
    (q : F.vec c.q) (v : F.vec b.u) : det c.u b.u ≠ 0 := by
  intro h
  have e := kick_equal chain same b.u
  have z : det b.u b.u = 0 := by simp [det,mul_comm]
  rw [h,z,mul_zero,mul_zero,add_zero,add_zero,kick_out] at e
  apply ab
  exact (F.separate s.axial
    (F.sub (F.mul (sign_mem F ht) (F.det_mem q v))
      (F.add (F.det_mem s.q v) (F.mul s.H (F.det_mem s.u v))))
    (F.det_mem s.u v) (by linear_combination -e)).2

theorem kick_det (s : ExitSlice a F) (fa : StageFacts a) {v : L × L} (fv : F.vec v) :
    Quad F (exit a) (det (out a) v) := by
  have p : F.mem a.P := F.sub s.H (F.dot_mem s.u s.q)
  have d : F.mem a.D := F.add F.one (F.dot_mem s.u s.u)
  have u := ((Quad.base p).minus (Quad.root F (exit a))).over d fa.nd
  have e : (a.P - exit a)/a.D = a.H - a.Z := by
    rw [exit,sub_sub_cancel,mul_div_cancel_left₀ _ fa.nd]
  rw [e] at u
  rw [kick_out]
  exact (Quad.base (F.det_mem s.q fv)).plus (u.times (F.det_mem s.u fv))

theorem kick_glass (s : ExitSlice a F) (ab : det a.u b.u ≠ 0)
    (chain : b.q = out a) (ht : τ*τ=1) (same : out b = scale τ (out c))
    (q : F.vec c.q) (v : F.vec b.u) (w : F.vec c.u) (g : F.mem c.H)
    (fa : StageFacts a) (fb : StageFacts b) (fc : StageFacts c) :
    Quad F (exit a) b.H := by
  have n := kick_cross s ab chain ht same q v
  have nt := sign_mem F ht
  have z (u : L × L) : det u u = 0 := by simp [det,mul_comm]
  have k : Quad F (exit a) (b.H - b.Z) := by
    have nd : det b.u c.u ≠ 0 := by
      intro e
      apply n
      unfold det at *
      linear_combination -e
    have e := kick_equal chain same c.u
    rw [z,mul_zero,add_zero] at e
    rw [show b.H-b.Z = (τ*det c.q c.u - det (out a) c.u)/det b.u c.u from
      (eq_div_iff nd).mpr (by linear_combination e)]
    exact ((Quad.base (F.mul nt (F.det_mem q w))).minus (kick_det s fa w)).over (F.det_mem v w) nd
  have j : Quad F (exit a) c.Z := by
    have e := kick_equal chain same b.u
    rw [z,mul_zero,add_zero] at e
    have eq : c.H-c.Z = (det (out a) b.u*τ - det c.q b.u)/det c.u b.u := by
      apply (eq_div_iff n).mpr
      rw [e]
      linear_combination -(det c.q b.u + (c.H-c.Z)*det c.u b.u) * ht
    have h := (((kick_det s fa v).times nt).minus (Quad.base (F.det_mem q v))).over (F.det_mem w v) n
    rw [← eq] at h
    simpa only [sub_sub_cancel] using (Quad.base g).minus h
  have sq : b.Z*b.Z = c.Z*c.Z := by
    have u := fb.unit
    have i := fc.unit
    unfold unitOut at u i
    rw [same] at u
    have de : dot (scale τ (out c)) (scale τ (out c)) = dot (out c) (out c) := by
      simp only [scale,dot]
      linear_combination ((out c).1*(out c).1+(out c).2*(out c).2)*ht
    rw [de] at u
    linear_combination u-i
  have h : Quad F (exit a) b.Z := by
    rcases mul_eq_zero.mp (show (b.Z-c.Z)*(b.Z+c.Z)=0 by linear_combination sq) with p | p
    · rw [sub_eq_zero.mp p]; exact j
    · rw [show b.Z = 0-c.Z by linear_combination p]; exact (Quad.base F.zero).minus j
  simpa only [sub_add_cancel] using k.plus h

#print axioms kick_out
#print axioms kick_equal
#print axioms kick_cross
#print axioms kick_det
#print axioms kick_glass
end Wedge.Mixed
