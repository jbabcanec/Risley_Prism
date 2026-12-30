import MixedData
import MixedPowers

/-! The two earlier stages live on a one-variable curve whose smaller
constant field omits a selected terminal magnitude. The arbitrary
scanner phase is added only after restoring all constants. -/
noncomputable section
namespace Wedge.Mixed
open Wedge.Cover Wedge.Flow Wedge.Graph Wedge.LastAxis Wedge.Angular Wedge.Terminal
open Wedge.OpticalDescent Wedge.Radicals Wedge.Ordered Wedge.Impact Wedge.Spatial
local notation "Diff" => Wedge.EulerExponents.Derivation
set_option maxHeartbeats 2400000
set_option maxRecDepth 4500
variable {L : Type} [Field L]

open Wedge.EulerExponents
variable {K : Subfield L} {I : L} {δ : Diff L} {X Y : Tick L} {z r : L}

abbrev vec (K : Subfield L) (u : L × L) := (constants K.subtype).vec u

theorem advance_field [IsAlgClosed K] {a : Stage L} (f : StageFacts a)
    (q : vec K a.q) (u : vec K a.u) (n : indexSq a ∈ K) :
    a.H ∈ K ∧ a.Z ∈ K ∧ vec K (out a) := by
  let C := constants K.subtype
  have h : a.H ∈ K := square_mem (by
    rw [f.roots.glass]
    exact K.sub_mem n (scalar_mem (C.dot_mem q q)))
  have hm := scalar_inside h
  have p := C.sub hm (C.dot_mem u q)
  have d := C.add C.one (C.dot_mem u u)
  have e : exit a ∈ K := square_mem (by
    unfold exit
    rw [f.roots.exitRoot]
    exact scalar_mem (C.sub (C.mul p p) (C.mul d (C.sub (scalar_inside n) C.one))))
  have zz : C.mem a.Z := by
    rw [f.roots.axial]
    exact C.sub hm (C.div (C.sub p (scalar_inside e)) d f.nd)
  exact ⟨h,scalar_mem zz,C.advance_mem q (C.sub hm zz) u⟩

theorem complex_mem [IsAlgClosed K] (hI : I*I = -1) : I ∈ K :=
  square_mem (by rw [hI]; exact K.neg_mem K.one_mem)

theorem scaled_phase (I s : L) (e : L × L) :
    phase I (scale s e) = s*phase I e := by simp only [phase,scale]; ring

variable [CharZero L] [IsAlgClosed L] [IsAlgClosed K]

theorem phase_curve (hI : I*I = -1) {u : L × L} (ux : u.1 ∈ K) (uy : u.2 ∈ K)
    (nu : dot u u ≠ 0) (norm : dot u u ∈ constantsOf δ)
    (speed : ∃ s : L, RationalExponent s ∧ δ.D (phase I u) = s*phase I u)
    (kz : z ∈ K) (nz : z ≠ 0) (dz : δ.D z = r*z) (nr : r ≠ 0) (rr : RationalExponent r) :
    vec (line (constantsOf δ ⊓ K) z) u := by
  let F := constantsOf δ ⊓ K
  obtain ⟨s,rs,dy⟩ := speed
  have i : I ∈ F := ⟨scalar_mem (i_fixed δ hI),complex_mem hI⟩
  have y : phase I u ∈ K := K.add_mem ux (K.mul_mem (complex_mem hI) uy)
  have n : dot u u ∈ F := ⟨norm,K.add_mem (K.mul_mem ux ux) (K.mul_mem uy uy)⟩
  exact face_from_phase (scalar_inside (line_base F z i)) hI nu
    (scalar_inside (line_base F z n)) (scalar_inside (target_line nz dz nr rr dy rs kz y))

omit [IsAlgClosed L] in
theorem scaled_rate {e : L × L} {s : L} (hI : I*I = -1) (rx : PhysicalTick X)
    (ry : PhysicalTick Y) (act : Block δ I X Y 2)
    (ns : s ≠ 0) (unit : dot e e = 1) (face : Y.c.u = scale s e) :
    s ∈ constantsOf δ ∧ ∃ v : L, RationalExponent v ∧ δ.D (phase I e) = v * phase I e := by
  have norm : dot Y.c.u Y.c.u = s*s := by
    rw [face]
    simp only [scale,dot] at unit ⊢
    linear_combination s*s*unit
  have cs : s ∈ constantsOf δ := scalar_mem (frozen_sq δ _ (by
    rw [← norm]; exact mem_fixed δ (act.second.norm 2)))
  obtain ⟨v,rv,hv⟩ := act.velocity hI rx.gc 2 ry.gc
  change δ.D (phase I Y.c.u) = v*phase I Y.c.u at hv
  rw [face,scaled_phase,δ.mul,show δ.D s = 0 from cs,zero_mul,zero_add,mul_left_comm v s] at hv
  exact ⟨cs,v,rv,mul_left_cancel₀ ns hv⟩

omit [IsAlgClosed L] in
theorem moving_label (hI : I*I = -1) (rx : PhysicalTick X) (ry : PhysicalTick Y)
    (act : Block δ I X Y 2) {e : L × L} (data : Earlier K Y e)
    (moving : δ.D (phase I Y.a.u) ≠ 0 ∨ δ.D (phase I Y.b.u) ≠ 0) :
    ∃ z r : L, z ∈ K ∧ z ≠ 0 ∧ δ.D z = r*z ∧ r ≠ 0 ∧ RationalExponent r := by
  rcases moving with a|b
  · obtain ⟨v,rv,hv⟩ := act.velocity hI rx.gc 0 ry.ga
    exact ⟨phase I Y.a.u,v,K.add_mem data.ax (K.mul_mem (complex_mem hI) data.ay),
      phase_ne hI ry.ga.u2,hv,fun h => a (hv.trans (by rw [h,zero_mul])),rv⟩
  · obtain ⟨v,rv,hv⟩ := act.velocity hI rx.gc 1 ry.gb
    exact ⟨phase I Y.b.u,v,K.add_mem data.bx (K.mul_mem (complex_mem hI) data.by'),
      phase_ne hI ry.gb.u2,hv,fun h => b (hv.trans (by rw [h,zero_mul])),rv⟩

#print axioms advance_field
#print axioms complex_mem
#print axioms scaled_phase
#print axioms phase_curve
#print axioms scaled_rate
#print axioms moving_label
end Wedge.Mixed
