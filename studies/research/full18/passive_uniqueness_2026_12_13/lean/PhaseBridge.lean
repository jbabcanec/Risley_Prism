import Init

/-!
The phase subspace in the passive three-prism problem, rank_bridge.md §§1,5.
In the application H has 12 coordinates, P has 3, and V has 34.
A is the hardware block, B the phase block, and D multiplies row k by k.
The speed block is D ∘ B. This file uses the independence of the 33 columns
as an explicit hypothesis. It does not assert that a given optical model has it.
-/

namespace Wedge.Passive
open Lean.Grind (AddCommMonoid)
open Lean.Grind.AddCommMonoid (add_zero zero_add)

variable {H P V : Type} [Zero H] [Zero P] [AddCommMonoid V]
variable {D : V → V}

/-- The common clock D is shared by both putative explanations. -/
structure Blocks (H P : Type) [Zero H] [Zero P] {V : Type} [AddCommMonoid V]
    (D : V → V) where
  A : H → V
  B : P → V
  A0 : A 0 = 0
  B0 : B 0 = 0
  D0 : D 0 = 0
  Dadd : ∀ x y, D (x + y) = D x + D y

namespace Blocks

variable (X Y : Blocks H P D)

/-- Columns in the order [U, DU, D²B], where U = [A,B]. -/
def packed (h : H) (p : P) (k : H) (q w : P) : V :=
  (X.A h + X.B p) + (D (X.A k) + D (X.B q)) + D (D (X.B w))

/-- Full column rank written as uniqueness of the packed coefficients. -/
def Independent : Prop :=
  ∀ {h p k q w h' p' k' q' w'}, X.packed h p k q w = X.packed h' p' k' q' w' →
    h = h' ∧ p = p' ∧ k = k' ∧ q = q' ∧ w = w'

def J (h : H) (p w : P) : V := (X.A h + X.B p) + D (X.B w)

def tangent (v : V) : Prop := ∃ h p w, X.J h p w = v

theorem pack_J (h : H) (p w : P) : X.packed h p 0 w 0 = X.J h p w := by
  simp only [packed, J, X.A0, X.B0, X.D0, zero_add, add_zero]

theorem pack_DJ (h : H) (p w : P) : X.packed 0 0 h p w = D (X.J h p w) := by
  simp only [packed, J, X.A0, X.B0, X.Dadd, zero_add]

/-- In particular, the 18 original columns are independent. -/
theorem J_injective (r : X.Independent) {h p w h' p' w'}
    (e : X.J h p w = X.J h' p' w') : h = h' ∧ p = p' ∧ w = w' := by
  rw [← X.pack_J, ← X.pack_J h' p' w'] at e
  obtain ⟨a,b,_,c,_⟩ := r e
  exact ⟨a,b,c⟩

/-- D sends a tangent vector back into the tangent space precisely when
the first vector is purely phase and its image purely speed with equal coefficients. -/
theorem clock_pair (r : X.Independent) {h p w h' p' w'}
    (e : D (X.J h p w) = X.J h' p' w') :
    h = 0 ∧ w = 0 ∧ h' = 0 ∧ p' = 0 ∧ p = w' := by
  rw [← X.pack_DJ, ← X.pack_J] at e
  obtain ⟨a,b,c,d,f⟩ := r e
  exact ⟨c,f,a.symm,b.symm,d⟩

theorem phase_J (p : P) : X.J 0 p 0 = X.B p := by
  simp only [J, X.A0, X.B0, X.D0, zero_add, add_zero]

theorem speed_J (w : P) : X.J 0 0 w = D (X.B w) := by
  simp only [J, X.A0, X.B0, zero_add]

theorem phase_iff (r : X.Independent) (v : V) :
    (X.tangent v ∧ X.tangent (D v)) ↔ ∃ p, X.B p = v := by
  constructor
  · rintro ⟨⟨h,p,w,rfl⟩,h',p',w',e⟩
    obtain ⟨a,b,_⟩ := X.clock_pair r e.symm
    exact ⟨p, by rw [a, b, X.phase_J]⟩
  · rintro ⟨p,rfl⟩
    exact ⟨⟨0,p,0,X.phase_J p⟩, ⟨0,0,p,X.speed_J p⟩⟩

theorem B_injective (r : X.Independent) {p q : P} (e : X.B p = X.B q) : p = q := by
  rw [← X.phase_J, ← X.phase_J q] at e
  exact (X.J_injective r e).2.1

/-- With the same tangent image, both phase and speed variations must
transform by a single bijection. This is a statement at one tangent space. -/
theorem common_change (rx : X.Independent) (ry : Y.Independent)
    (same : ∀ v, X.tangent v ↔ Y.tangent v) :
    ∃ C : P → P, (∀ p q, C p = C q → p = q) ∧ (∀ q, ∃ p, C p = q) ∧
      (∀ p, X.B p = Y.B (C p)) ∧ (∀ p, X.J 0 0 p = Y.J 0 0 (C p)) := by
  have equiv (v : V) : (∃ p, X.B p = v) ↔ (∃ q, Y.B q = v) := by
    rw [← X.phase_iff rx, ← Y.phase_iff ry, same v, same (D v)]
  have witness (p : P) : ∃ q, Y.B q = X.B p := (equiv _).mp ⟨p,rfl⟩
  let C (p : P) := Classical.choose (witness p)
  have eq (p : P) : X.B p = Y.B (C p) := (Classical.choose_spec (witness p)).symm
  refine ⟨C, ?_, ?_, eq, ?_⟩
  · intro p q e
    apply X.B_injective rx
    rw [eq p, eq q, e]
  · intro q
    obtain ⟨p,hp⟩ := (equiv _).mpr ⟨q,rfl⟩
    exact ⟨p, Y.B_injective ry ((eq p).symm.trans hp)⟩
  · intro p
    rw [X.speed_J, Y.speed_J, eq p]

/-- Every such change is linear when the phase blocks are linear.
The scalar action is given explicitly to stay independent of a choice of field. -/
theorem change_linear {K : Type} [Add P] (sm : K → P → P) (sv : K → V → V)
    (ry : Y.Independent) {C : P → P} (matchB : ∀ p, X.B p = Y.B (C p))
    (xa : ∀ p q, X.B (p + q) = X.B p + X.B q)
    (ya : ∀ p q, Y.B (p + q) = Y.B p + Y.B q)
    (xs : ∀ a p, X.B (sm a p) = sv a (X.B p))
    (ys : ∀ a p, Y.B (sm a p) = sv a (Y.B p)) :
    (∀ p q, C (p + q) = C p + C q) ∧ (∀ a p, C (sm a p) = sm a (C p)) := by
  constructor
  · intro p q
    apply Y.B_injective ry
    rw [← matchB, xa, ya, matchB p, matchB q]
  · intro a p
    apply Y.B_injective ry
    rw [← matchB, xs, ys, matchB p]

end Blocks
end Wedge.Passive

#print axioms Wedge.Passive.Blocks.J_injective
#print axioms Wedge.Passive.Blocks.clock_pair
#print axioms Wedge.Passive.Blocks.phase_iff
#print axioms Wedge.Passive.Blocks.common_change
#print axioms Wedge.Passive.Blocks.change_linear
