import StackLine

/-! The common screen or outgoing direction forces algebraic dependence
of the alternate phase on the true one. -/
noncomputable section
namespace Wedge.Cover
open Wedge.Terminal Wedge.RotorAlignment Wedge.Radicals
open Wedge.LastAxis Wedge.Angular Wedge.Spatial Wedge.Graph
open scoped IntermediateField
variable {L : Type} [Field L] [CharZero L]
set_option maxHeartbeats 2600000

theorem phase_algebraic {C : Subfield L} {I : L} {a b : Stage L}
    (ci : (constants C.subtype).mem I) (hi : I*I = -1)
    (fa : StageFacts a) (fb : StageFacts b) (ga : StageGeneric a) (gb : StageGeneric b)
    (A : Fixed (constants C.subtype) a) (B : Fixed (constants C.subtype) b)
    (ua : (constants C.subtype).mem (dot a.u a.u))
    (ub : (constants C.subtype).mem (dot b.u b.u))
    (same : a.y = b.y ∨ ∃ τ, τ*τ = 1 ∧ out b = scale τ (out a)) :
    IsAlgebraic C⟮phase I a.u⟯ (phase I b.u) := by
  let M := C⟮phase I a.u⟯
  let R := algebraicClosure M L
  let F := constants R.val.toRingHom
  have mem_iff (x : L) : F.mem x ↔ IsAlgebraic M x := by
    rw [← mem_algebraicClosure_iff]
    constructor
    · rintro ⟨e,rfl⟩
      exact e.property
    · intro h
      exact ⟨⟨x,h⟩,rfl⟩
  have base (e : M) : F.mem (e : L) :=
    (mem_iff _).mpr (isAlgebraic_algebraMap e)
  have up {x : L} (h : (constants C.subtype).mem x) : F.mem x := by
    obtain ⟨e,rfl⟩ := h
    exact base (algebraMap C M e)
  have extend {s : Stage L} (h : Fixed (constants C.subtype) s) : Fixed F s :=
    ⟨⟨up h.p.1,up h.p.2⟩,⟨up h.q.1,up h.q.2⟩,up h.H,up h.d⟩
  have sq : SquareClosed F := by
    intro x h
    rw [mem_iff] at h ⊢
    exact IsAlgebraic.of_pow (by decide : 0 < 2) (by rw [pow_two]; exact h)
  have p : F.mem (phase I a.u) :=
    base ⟨phase I a.u,IntermediateField.subset_adjoin C _ (Set.mem_singleton _)⟩
  have u := face_from_phase (up ci) hi ga.u2 (up ua) p
  obtain ⟨_,oq,sy⟩ := known_exit sq (extend A) fa u
  have v : F.vec b.u := by
    rcases same with h | ⟨τ,ht,e⟩
    · rw [h] at sy
      exact face_from_screen sq (extend B) fb gb (up ub) sy
    · have t : F.mem τ := sq τ (by rw [ht]; exact F.one)
      apply face_from_out sq (extend B) fb gb (up ub)
      rw [e]
      exact ⟨F.mul t oq.1,F.mul t oq.2⟩
  exact (mem_iff _).mp (F.add v.1 (F.mul (up ci) v.2))

#print axioms phase_algebraic
end Wedge.Cover
