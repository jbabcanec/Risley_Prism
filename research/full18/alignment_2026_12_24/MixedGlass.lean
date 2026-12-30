import MixedNorm
import MixedProjection
import MixedTests

/-! The second glass root cannot occur in the first quadratic
extension, as the norm would be a rational square with a simple zero. -/
noncomputable section
namespace Wedge.Mixed
open Wedge.Cover Wedge.Flow Wedge.Graph Wedge.LastAxis Wedge.Angular Wedge.Terminal
open Wedge.OpticalDescent Wedge.Radicals Wedge.Ordered Wedge.Impact Wedge.Spatial
local notation "Diff" => Wedge.EulerExponents.Derivation
set_option maxHeartbeats 2400000
set_option maxRecDepth 4500
variable {L : Type} [Field L]

open Wedge.RotorRadical Wedge.RotorAlignment
variable {K : Type} [Field K] [CharZero K] [CharZero L] [IsAlgClosed K]
variable {φ : RatFunc K →+* L} {a b : Stage L}

theorem glass_outside (t : Turn φ a) (fa : StageFacts a) (fb : StageFacts b)
    (inc : dot a.q a.q ≠ 0) (chain : b.q = out a)
    (wedge : (frozenBase φ).mem (dot a.u a.u)) (index : (frozenBase φ).mem (indexSq b))
    (fresh : Fresh a (indexSq b)) :
    ¬ Quad (rotorBase φ) (exit a) b.H := by
  intro q
  let F := rotorBase φ
  let C := frozenBase φ
  let d := a.D
  let h := a.H
  let k := indexSq b-1
  let g := indexSq a-1
  let U := h*h+k
  let J := k*(d*U-g)^2
  let B := h*((2-d)*U-g)
  have ck : C.mem k := C.sub index C.one
  have cg : C.mem g := C.sub t.fixed.index C.one
  have cd : C.mem d := C.add C.one wedge
  have ch : C.mem h := t.fixed.H
  have cu : C.mem U := C.add (C.mul ch ch) ck
  have un : U ≠ 0 := fresh.nonzero
  have two : C.mem 2 := by rw [show (2:L) = 1+1 by norm_num]; exact C.add C.one C.one
  have cb : C.mem B := C.mul ch (C.sub (C.mul (C.sub two cd) cu) cg)
  have cj : C.mem (0-J) := by
    have x := C.sub (C.mul cd cu) cg
    unfold J
    rw [pow_two]
    exact C.sub C.zero (C.mul ck (C.mul x x))
  have nb : B ≠ 0 := by
    apply mul_ne_zero fa.valid.hH
    intro e
    apply fresh.center
    change (d-2)*U+g = 0
    linear_combination -e
  have nj : 0-J ≠ 0 := by
    rw [zero_sub]
    exact neg_ne_zero.mpr (mul_ne_zero fb.nn1 (pow_ne_zero 2 fresh.simple))
  obtain ⟨irr,s⟩ := t.irrational fa inc
  have fk : F.mem k := frozenEmbedding φ _ ck
  have fg : F.mem g := frozenEmbedding φ _ cg
  have fd : F.mem d := frozenEmbedding φ _ cd
  have fp : F.mem a.P := F.sub s.H (F.dot_mem s.u s.q)
  have eq : exit a * exit a = a.P*a.P - d*g := fa.roots.exitRoot
  have fr : F.mem (exit a * exit a) := by rw [eq]; exact F.sub (F.mul fp fp) (F.mul fd fg)
  have ax : a.Z*d = d*h - a.P + exit a := by unfold exit h d; ring
  have sq : (b.H*d)*(b.H*d) = (a.Z*d)*(a.Z*d) + d*d*k := by
    have u := fa.unit
    unfold unitOut at u
    unfold k indexSq
    rw [chain]
    linear_combination -d*d*u
  obtain ⟨y,fy,yy⟩ := norm_square irr fr (F.sub (F.mul fd s.H) fp)
    (F.mul (F.mul fd fd) fk) ax sq (q.times fd)
  have norm : U*(y*y) = d*d*((B - 2*U*dot a.u a.q)^2 + J) := by
    rw [yy]
    exact norm_formula h d k g (dot a.u a.q) (exit a) eq
  obtain ⟨c,hc⟩ := (show C.mem U from cu)
  obtain ⟨u,hu⟩ := IsAlgClosed.exists_pow_nat_eq c (n:=2) (by decide)
  rw [pow_two] at hu
  have uu : emb φ u * emb φ u = U := by rw [← map_mul,hu]; exact hc
  have fu : F.mem (emb φ u) := frozenEmbedding φ _ ⟨u,rfl⟩
  have fy' : F.mem (emb φ u*y/d) := F.div (F.mul fu fy) fd fa.nd
  apply projection_not_square t inc cb cj (C.mul two cu) nb nj (mul_ne_zero two_ne_zero un) fy'
  have nd : d ≠ 0 := fa.nd
  rw [div_mul_div_comm]
  apply (div_eq_iff (mul_ne_zero nd nd)).mpr
  rw [mul_mul_mul_comm,uu,norm]
  ring

#print axioms glass_outside
end Wedge.Mixed
