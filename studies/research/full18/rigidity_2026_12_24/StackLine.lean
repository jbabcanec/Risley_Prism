import StackCommon

/-! A fixed-length direction is algebraic from its line of incidence.
Completing the square in the unknown flight factor also handles
isotropic displacement vectors over the complex field. -/
noncomputable section
namespace Wedge.Cover
open Wedge.Terminal Wedge.RotorAlignment Wedge.Radicals
open Wedge.LastAxis Wedge.Angular Wedge.Spatial Wedge.Graph
variable {L : Type} [Field L] {F : Base L} {a : Stage L}
set_option maxHeartbeats 1800000

def SquareClosed (F : Base L) : Prop := ∀ x : L, F.mem (x*x) → F.mem x

theorem direction_mem (sq : SquareClosed F)
    {r u : L × L} {s : L} (hr : F.vec r) (hu : F.mem (dot u u))
    (hs : s ≠ 0) (h : dot r r ≠ dot u u)
    (v : F.vec (scale s (direction r u))) : F.vec u := by
  let w := scale s (direction r u)
  let A := dot r r - dot u u
  let B := dot w r
  have na : A ≠ 0 := sub_ne_zero.mpr h
  have ca : F.mem A := F.sub (F.dot_mem hr hr) hu
  have cb : F.mem B := F.dot_mem v hr
  have rel : (A*s-B)*(A*s-B) = B*B - A*dot w w := by
    simp only [w,A,B,dot,scale,direction]
    ring
  have cs : F.mem (A*s-B) := sq _ (by
    rw [rel]
    exact F.sub (F.mul cb cb) (F.mul ca (F.dot_mem v v)))
  have ms : F.mem s := by
    have e := F.div (F.add cs cb) ca na
    rw [sub_add_cancel,mul_div_cancel_left₀ _ na] at e
    exact e
  have fst := F.sub (F.div v.1 ms hs) hr.1
  have snd := F.sub (F.div v.2 ms hs) hr.2
  simp only [scale,direction,mul_div_cancel_left₀ _ hs,add_sub_cancel_left] at fst snd
  exact ⟨fst,snd⟩

theorem kick_nonzero (fa : StageFacts a) : a.H - a.Z ≠ 0 := by
  intro h
  have e := fa.unit
  apply fa.nn1
  have u : out a = a.q := by simp [out,h,advance]
  unfold unitOut at e
  rw [u,← sub_eq_zero.mp h,add_comm] at e
  exact sub_eq_zero.mpr e

theorem known_exit (sq : SquareClosed F) (f : Fixed F a) (fa : StageFacts a)
    (u : F.vec a.u) : F.mem a.Z ∧ F.vec (out a) ∧ F.vec a.y := by
  have p := F.sub f.H (F.dot_mem u f.q)
  have d := F.add F.one (F.dot_mem u u)
  have E : F.mem (exit a) := sq _ (by
    rw [exit,fa.roots.exitRoot]
    exact F.sub (F.mul p p) (F.mul d (F.sub f.index F.one)))
  have z : F.mem a.Z := by
    rw [fa.roots.axial]
    exact F.sub f.H (F.div (F.sub p E) d fa.nd)
  have q' : F.vec (out a) := F.advance_mem f.q (F.sub f.H z) u
  have r := F.inside_mem f.q f.H fa.valid.hH
  have v : F.vec a.c := F.advance_mem f.p (F.add F.three f.d) r
  have den := F.sub F.one (F.dot_mem u r)
  have flight : F.mem a.B := F.div (F.sub f.d (F.dot_mem u v)) den fa.valid.hden
  have s := F.mul flight (F.sub (F.div f.H z fa.valid.hZ) F.one)
  refine ⟨z,q',?_⟩
  rw [Stage.y,terminal_position _ _ _ _ _ _ _ fa.valid.hH fa.valid.hZ fa.valid.hit fa.valid.hden]
  exact F.advance_mem v s ⟨F.add r.1 u.1,F.add r.2 u.2⟩

theorem face_from_screen (sq : SquareClosed F) (f : Fixed F a)
    (fa : StageFacts a) (ga : StageGeneric a) (u : F.mem (dot a.u a.u))
    (sy : F.vec a.y) : F.vec a.u := by
  have r : F.vec a.r := F.inside_mem f.q f.H fa.valid.hH
  have c : F.vec a.c := F.advance_mem f.p (F.add F.three f.d) r
  have kick : a.H / a.Z - 1 ≠ 0 :=
    sub_ne_zero.mpr (fun h => kick_nonzero fa (sub_eq_zero.mpr
      ((div_eq_one_iff_eq fa.valid.hZ).mp h)))
  apply direction_mem sq r u (mul_ne_zero fa.flight kick) ga.rq
  have j : a.y = advance a.c (a.B * (a.H/a.Z-1)) (direction a.r a.u) :=
    terminal_position _ _ _ _ _ _ _ fa.valid.hH fa.valid.hZ fa.valid.hit fa.valid.hden
  rw [j] at sy
  have e := F.sub sy.1 c.1
  have g := F.sub sy.2 c.2
  simp only [advance,add_sub_cancel_left] at e g
  exact ⟨e,g⟩

theorem face_from_out (sq : SquareClosed F) (f : Fixed F a)
    (fa : StageFacts a) (ga : StageGeneric a) (u : F.mem (dot a.u a.u))
    (so : F.vec (out a)) : F.vec a.u := by
  have e := F.sub so.1 f.q.1
  have g := F.sub so.2 f.q.2
  simp only [out,advance,add_sub_cancel_left] at e g
  apply direction_mem sq (r:=(0,0)) ⟨F.zero,F.zero⟩ u (kick_nonzero fa)
  · simpa [dot] using ga.u2.symm
  · simp only [direction,zero_add]
    exact ⟨e,g⟩

variable [CharZero L]
theorem face_from_phase {I : L} (ci : F.mem I) (hi : I*I = -1)
    {u : L × L} (n : dot u u ≠ 0) (hu : F.mem (dot u u))
    (p : F.mem (phase I u)) : F.vec u := by
  have prod : phase I u * (u.1 - I*u.2) = dot u u := by
    unfold phase dot
    linear_combination -(u.2*u.2)*hi
  have d := F.div hu p (phase_ne hi n)
  rw [← prod,mul_div_cancel_left₀ _ (phase_ne hi n)] at d
  have two : F.mem 2 := by rw [show (2:L) = 1+1 by norm_num]; exact F.add F.one F.one
  have x := F.div (F.add p d) two (by norm_num)
  have y := F.div (F.mul ci (F.sub d p)) two (by norm_num)
  have xe : (phase I u + (u.1-I*u.2))/2 = u.1 := by unfold phase; ring
  have ye : I * ((u.1-I*u.2) - phase I u)/2 = u.2 := by
    unfold phase
    linear_combination -u.2*hi
  rw [xe] at x
  rw [ye] at y
  exact ⟨x,y⟩

#print axioms direction_mem
#print axioms kick_nonzero
#print axioms known_exit
#print axioms face_from_screen
#print axioms face_from_out
#print axioms face_from_phase
end Wedge.Cover
