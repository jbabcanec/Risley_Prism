import MixedBase

/-! One-variable algebraic exchange and preservation under a
translation of any other nonconstant element of the same function field. -/
noncomputable section
namespace Wedge.Mixed
open Wedge.Cover Wedge.Flow Wedge.Graph Wedge.LastAxis Wedge.Angular Wedge.Terminal
open Wedge.OpticalDescent Wedge.Radicals Wedge.Ordered Wedge.Impact Wedge.Spatial
local notation "Diff" => Wedge.EulerExponents.Derivation
set_option maxHeartbeats 2400000
set_option maxRecDepth 4500
variable {L : Type} [Field L]

open IntermediateField
open scoped IntermediateField
variable {F G : Subfield L} {x y z : L}

def line (F : Subfield L) (x : L) := (algebraicClosure F⟮x⟯ L).toSubfield

theorem line_closed [IsAlgClosed L] (F : Subfield L) (x : L) :
    IsAlgClosed (line F x) := (algebraicClosure.isAlgClosure F⟮x⟯ L).isAlgClosed

theorem line_mem : x ∈ line F y ↔ IsAlgebraic F⟮y⟯ x := mem_algebraicClosure_iff

theorem line_base (F : Subfield L) (y : L) : F ≤ line F y := by
  intro x hx
  exact (algebraicClosure F⟮y⟯ L).algebraMap_mem (algebraMap F F⟮y⟯ ⟨x,hx⟩)

theorem line_self (F : Subfield L) (x : L) : x ∈ line F x :=
  (algebraicClosure F⟮x⟯ L).algebraMap_mem ⟨x,subset_adjoin F _ (Set.mem_singleton x)⟩

theorem line_map [IsAlgClosed G] (σ : L →+* L)
    (sub : ∀ w ∈ F, σ w ∈ G) (h : σ x ∈ G) (e : y ∈ line F x) : σ y ∈ G := by
  apply field_mem
  apply alg_transport (A:=F⟮x⟯) σ _ (line_mem.mp e)
  intro w
  suffices m : ∀ z ∈ F⟮x⟯, σ z ∈ G from ⟨⟨_,m w w.property⟩,rfl⟩
  intro z hz
  induction hz using IntermediateField.adjoin_induction with
  | mem u hu => rw [Set.mem_singleton_iff] at hu; rw [hu]; exact h
  | algebraMap u => exact sub _ u.property
  | add _ _ _ _ a b => rw [map_add]; exact G.add_mem a b
  | mul _ _ _ _ a b => rw [map_mul]; exact G.mul_mem a b
  | inv _ _ a => rw [map_inv₀]; exact G.inv_mem a

theorem line_le [IsAlgClosed G] (sub : F ≤ G) (h : x ∈ G) : line F x ≤ G :=
  fun _ e => line_map (F:=F) (G:=G) (RingHom.id L) (fun _ k => sub k) h e

theorem line_exchange (h : y ∈ line F x) (n : Transcendental F y) : x ∈ line F y := by
  by_contra bad
  let u : Unit → L := fun _ => y
  have nu : AlgebraicIndependent F u := (algebraicIndependent_singleton_iff ()).mpr n
  have nx : Transcendental (Algebra.adjoin F (Set.range u)) x := by
    rw [show Set.range u = {y} from Set.range_const]
    exact fun q => bad (line_mem.mpr (isAlgebraic_adjoin_iff.mpr q))
  have aux := AlgebraicIndependent.option_iff.mpr ⟨nu,nx⟩
  have no := aux.transcendental_adjoin (i:=some ()) (s:={none}) (by simp)
  rw [Set.image_singleton] at no
  exact no (isAlgebraic_adjoin_iff.mp (line_mem.mp h))

theorem line_swap [IsAlgClosed L] (h : y ∈ line F x) (n : Transcendental F y) :
    line F y = line F x := by
  let : IsAlgClosed (line F y) := line_closed F y
  let : IsAlgClosed (line F x) := line_closed F x
  exact le_antisymm (line_le (line_base _ _) h)
    (line_le (line_base _ _) (line_exchange h n))

theorem line_out [IsAlgClosed L] (sub : F ≤ G) (h : y ∈ line F x)
    (ny : Transcendental G y) : line F y = line F x :=
  line_swap h (fun k => ny (alg_subfield sub k))

def composite (C B : Subfield L) : Subfield L := (adjoin C (B : Set L)).toSubfield

theorem comp_left (C B : Subfield L) : C ≤ composite C B := by
  intro x h
  exact (adjoin C (B : Set L)).algebraMap_mem ⟨x,h⟩

theorem comp_right (C B : Subfield L) : B ≤ composite C B :=
  fun _ h => subset_adjoin C _ h

theorem comp_le {C B : Subfield L} (p : C ≤ G) (q : B ≤ G) : composite C B ≤ G := by
  intro x hx
  change x ∈ adjoin C (B : Set L) at hx
  induction hx using IntermediateField.adjoin_induction with
  | mem _ h => exact q h
  | algebraMap u => exact p u.property
  | add _ _ _ _ a b => exact G.add_mem a b
  | mul _ _ _ _ a b => exact G.mul_mem a b
  | inv _ _ a => exact G.inv_mem a

#print axioms line_swap
#print axioms line_out
#print axioms comp_left
#print axioms comp_right
#print axioms comp_le
#print axioms line_closed
#print axioms line_mem
#print axioms line_base
#print axioms line_self
#print axioms line_map
#print axioms line_le
#print axioms line_exchange
end Wedge.Mixed
