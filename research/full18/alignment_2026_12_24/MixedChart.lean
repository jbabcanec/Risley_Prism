import MixedTrace

/-! Restrict the optical data needed for each terminal radical
to a one-variable curve and an extension by constants. -/
noncomputable section
namespace Wedge.Mixed
open Wedge.Cover Wedge.Flow Wedge.Graph Wedge.LastAxis Wedge.Angular Wedge.Terminal
open Wedge.OpticalDescent Wedge.Radicals Wedge.Ordered Wedge.Impact Wedge.Spatial
local notation "Diff" => Wedge.EulerExponents.Derivation
set_option maxHeartbeats 2400000
set_option maxRecDepth 4500
variable {L : Type} [Field L]

variable {K : Subfield L} {I : L} {δ : Diff L} {X Y : Tick L} {s : L} {e : L × L}

structure Captured (M C : Subfield L) (I : L) (X Y : Tick L) (e : L × L) : Prop where
  norm : dot Y.c.q Y.c.q ∈ M
  projection : dot e Y.c.q ∈ M
  phases : upperSet I X Y ⊆ (composite C M : Set L)

theorem span_into {S : Set L} (sub : S ⊆ (composite (constantsOf δ) K : Set L))
    {x : L} (h : (span δ S).mem x) : x ∈ composite (constantsOf δ) K := by
  obtain ⟨z,rfl⟩ := h
  exact (show IntermediateField.adjoin (constantsOf δ) S ≤
    IntermediateField.adjoin (constantsOf δ) (K : Set L) from
      IntermediateField.adjoin_le_iff.mpr sub) z.property

variable [CharZero L] [IsAlgClosed L] [IsAlgClosed K]

theorem capture (hI : I*I = -1) (rx : PhysicalTick X) (ry : PhysicalTick Y)
    (act : Block δ I X Y 2) (data : Earlier K Y e)
    (ns : s ≠ 0) (unit : dot e e = 1) (face : Y.c.u = scale s e)
    (moving : δ.D (phase I Y.a.u) ≠ 0 ∨ δ.D (phase I Y.b.u) ≠ 0) :
    ∃ z : L, z ∈ K ∧ Captured (line (constantsOf δ ⊓ K) z) (constantsOf δ) I X Y e := by
  obtain ⟨z,r,kz,nz,dz,nr,rr⟩ := moving_label hI rx ry act data moving
  let C := constantsOf δ
  let F := C ⊓ K
  let M := line F z
  let : IsAlgClosed M := line_closed F z
  obtain ⟨cs,ds⟩ := scaled_rate hI rx ry act ns unit face
  have a : vec M Y.a.u := phase_curve hI data.ax data.ay ry.ga.u2 (act.second.norm 0)
    (act.velocity hI rx.gc 0 ry.ga) kz nz dz nr rr
  have b : vec M Y.b.u := phase_curve hI data.bx data.by' ry.gb.u2 (act.second.norm 1)
    (act.velocity hI rx.gc 1 ry.gb) kz nz dz nr rr
  have v : vec M e := phase_curve hI data.ex data.ey (by rw [unit]; exact one_ne_zero)
    (by rw [unit]; exact C.one_mem) ds kz nz dz nr rr
  have liftIn {x : L} (hx : δ.D x = 0) (kx : x ∈ K) : x ∈ M := line_base F z ⟨hx,kx⟩
  have q : vec M Y.a.q := ⟨scalar_inside (liftIn act.second.q1 data.qx),
    scalar_inside (liftIn act.second.q2 data.qy)⟩
  obtain ⟨_,za,qa⟩ := advance_field ry.fa q a (liftIn (act.second.glass 0) data.n₁)
  have qb : vec M Y.b.q := by rw [ry.stack.air2]; exact qa
  obtain ⟨hb,zb,qb'⟩ := advance_field ry.fb qb b (liftIn (act.second.glass 1) data.n₂)
  have qc : vec M Y.c.q := by rw [ry.stack.air3]; exact qb'
  refine ⟨z,kz,scalar_mem ((constants M.subtype).dot_mem qc qc),
    scalar_mem ((constants M.subtype).dot_mem v qc),?_⟩
  have dx : δ.D (phase I X.c.u) = phase I X.c.u :=
    (act.source 2).trans (if_pos rfl)
  have p {u : L × L} (h : vec M u) : phase I u ∈ composite C M :=
    comp_right C M (M.add_mem (scalar_mem h.1) (M.mul_mem (complex_mem hI) (scalar_mem h.2)))
  intro x hx
  simp only [upperSet,Set.mem_insert_iff,Set.mem_singleton_iff] at hx
  rcases hx with rfl|rfl|rfl|rfl|rfl|rfl|rfl
  · exact source_line (K:=K) nz dz nr rr dx
  · exact p a
  · exact p b
  · rw [face,scaled_phase]
    exact (composite C M).mul_mem (comp_left C M cs) (p v)
  · exact comp_right C M za
  · exact comp_right C M hb
  · exact comp_right C M zb

#print axioms span_into
#print axioms capture
end Wedge.Mixed
