import Mathlib.FieldTheory.Perfect
import Mathlib.Order.Zorn
import EulerExponents
import Mathlib.Tactic.Ring
import Mathlib.Tactic.FieldSimp

/-! Maximal extensions of partially defined differentials. The
domain of each partial differential is a subfield of the ambient
field. A determination of the slope at one new point suffices. -/
noncomputable section
namespace Wedge.Tangent
open Set
local notation "Diff" => Wedge.EulerExponents.Derivation
variable {K : Type} [Field K]
set_option maxHeartbeats 1400000

structure Partial (P : Set (K × K)) : Prop where
  zero : (0,0) ∈ P
  one : (1,0) ∈ P
  add : ∀ {x a y b}, (x,a) ∈ P → (y,b) ∈ P → (x+y,a+b) ∈ P
  neg : ∀ {x a}, (x,a) ∈ P → (-x,-a) ∈ P
  mul : ∀ {x a y b}, (x,a) ∈ P → (y,b) ∈ P → (x*y,a*y+x*b) ∈ P
  inv : ∀ {x a}, (x,a) ∈ P → x ≠ 0 → ∃ b, (x⁻¹,b) ∈ P
  unique : ∀ {x a b}, (x,a) ∈ P → (x,b) ∈ P → a = b

namespace Partial
variable {P : Set (K × K)} (p : Partial P)
def field (p : Partial P) : Subfield K where
  carrier := {x | ∃ a, (x,a) ∈ P}
  zero_mem' := ⟨_,p.zero⟩
  one_mem' := ⟨_,p.one⟩
  add_mem' := by rintro x y ⟨a,h⟩ ⟨b,k⟩; exact ⟨_,p.add h k⟩
  neg_mem' := by rintro x ⟨a,h⟩; exact ⟨_,p.neg h⟩
  mul_mem' := by rintro x y ⟨a,h⟩ ⟨b,k⟩; exact ⟨_,p.mul h k⟩
  inv_mem' := by
    rintro x ⟨a,h⟩
    by_cases e : x = 0
    · rw [e,inv_zero]
      exact ⟨_,p.zero⟩
    · exact p.inv h e

theorem present (x : p.field) : ∃ a, (x.val,a) ∈ P := x.property
def slope (x : p.field) : K := Classical.choose (p.present x)
theorem graph (x : p.field) : (x.val,p.slope x) ∈ P :=
  Classical.choose_spec (p.present x)

theorem total (step : ∀ Q : Set (K × K), Partial Q → ∀ x : K,
    ∃ R, Partial R ∧ Q ⊆ R ∧ ∃ a, (x,a) ∈ R) (init : Partial P) :
    ∃ D : Diff K, ∀ x a, (x,a) ∈ P → D.D x = a := by
  have chain : ∀ c ⊆ {Q : Set (K × K) | Partial Q},
      IsChain (fun x y => x ⊆ y) c → c.Nonempty →
      ∃ ub, Partial ub ∧ ∀ s ∈ c, s ⊆ ub := by
    intro c sub linear ne
    obtain ⟨q,hq⟩ := ne
    have both (x y : K × K) (hx : x ∈ ⋃₀ c) (hy : y ∈ ⋃₀ c) :
        ∃ t ∈ c, x ∈ t ∧ y ∈ t := by
      obtain ⟨a,ha,xa⟩ := mem_sUnion.mp hx
      obtain ⟨b,hb,yb⟩ := mem_sUnion.mp hy
      rcases linear.total ha hb with h|h
      · exact ⟨b,hb,h xa,yb⟩
      · exact ⟨a,ha,xa,h yb⟩
    have inside {U} (u : U ∈ c) : Partial U := sub u
    refine ⟨⋃₀ c,⟨subset_sUnion_of_mem hq (inside hq).zero,
      subset_sUnion_of_mem hq (inside hq).one,?_,?_,?_,?_,?_⟩,fun _ h => subset_sUnion_of_mem h⟩
    · intro x a y b h k
      obtain ⟨t,g,i,j⟩ := both _ _ h k
      exact subset_sUnion_of_mem g ((inside g).add i j)
    · intro x a h
      obtain ⟨t,g,i⟩ := mem_sUnion.mp h
      exact subset_sUnion_of_mem g ((inside g).neg i)
    · intro x a y b h k
      obtain ⟨t,g,i,j⟩ := both _ _ h k
      exact subset_sUnion_of_mem g ((inside g).mul i j)
    · intro x a h nz
      obtain ⟨t,g,i⟩ := mem_sUnion.mp h
      obtain ⟨b,j⟩ := (inside g).inv i nz
      exact ⟨b,subset_sUnion_of_mem g j⟩
    · intro x a b h k
      obtain ⟨t,g,i,j⟩ := both _ _ h k
      exact (inside g).unique i j
  obtain ⟨Q,sub,hQ⟩ := zorn_subset_nonempty {Q : Set (K × K) | Partial Q} chain P init
  have q : Partial Q := hQ.prop
  have ex (x : K) : ∃ a, (x,a) ∈ Q := by
    obtain ⟨R,r,incl,a,ha⟩ := step Q q x
    exact ⟨a,hQ.le_of_ge r incl ha⟩
  choose f hf using ex
  exact ⟨⟨f,fun x y => q.unique (hf _) (q.add (hf x) (hf y)),
    fun x y => q.unique (hf _) (q.mul (hf x) (hf y))⟩,fun x _ h => q.unique (hf x) (sub h)⟩

#print axioms field
#print axioms total
end Partial
end Wedge.Tangent
