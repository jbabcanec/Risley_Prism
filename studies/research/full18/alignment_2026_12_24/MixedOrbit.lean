import MixedFresh
import SplitLevels

/-! Adjoining constants to a field with an independent coordinate.
An individual element and its translates require only a finite
extension of the same rational function field. -/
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
variable {F : Type} [Field F] [Algebra F L]

def Bounded (F : Type) [Field F] [Algebra F L] (α : ℕ → L →+* L) (x : L) : Prop :=
  ∃ E : IntermediateField F L, FiniteDimensional F E ∧ ∀ n, α n x ∈ E

variable {α : ℕ → L →+* L} {x y : L}

theorem Bounded.add (f : Bounded F α x) (g : Bounded F α y) : Bounded F α (x+y) := by
  obtain ⟨E,hE,e⟩ := f
  obtain ⟨G,hG,g⟩ := g
  refine ⟨E ⊔ G,finiteDimensional_sup E G,fun n => ?_⟩
  rw [map_add]
  exact (E ⊔ G).add_mem ((show E ≤ E ⊔ G from le_sup_left) (e n)) ((show G ≤ E ⊔ G from le_sup_right) (g n))

theorem Bounded.mul (f : Bounded F α x) (g : Bounded F α y) : Bounded F α (x*y) := by
  obtain ⟨E,hE,e⟩ := f
  obtain ⟨G,hG,g⟩ := g
  refine ⟨E ⊔ G,finiteDimensional_sup E G,fun n => ?_⟩
  rw [map_mul]
  exact (E ⊔ G).mul_mem ((show E ≤ E ⊔ G from le_sup_left) (e n)) ((show G ≤ E ⊔ G from le_sup_right) (g n))

theorem Bounded.inv (f : Bounded F α x) : Bounded F α x⁻¹ := by
  obtain ⟨E,hE,e⟩ := f
  refine ⟨E,hE,fun n => ?_⟩
  rw [map_inv₀]
  exact E.inv_mem (e n)

theorem Bounded.fixed (eq : ∀ n, α n x = x) (h : IsAlgebraic F x) :
    Bounded F α x := by
  have f : FiniteDimensional F F⟮x⟯ := finiteDimensional_adjoin
    (by intro y hy; rw [Set.mem_singleton_iff] at hy; rw [hy]; exact isAlgebraic_iff_isIntegral.mp h)
  refine ⟨F⟮x⟯,f,fun n => ?_⟩
  rw [eq]
  exact subset_adjoin F _ (Set.mem_singleton x)

theorem Bounded.inside (h : ∀ n, ∃ w : F, algebraMap F L w = α n x) :
    Bounded F α x := by
  refine ⟨⊥,inferInstance,fun n => ?_⟩
  obtain ⟨w,hw⟩ := h n
  rw [← hw]
  exact IntermediateField.algebraMap_mem _ w

theorem Bounded.adjoined {C : Subfield L} {S : Set L} (eq : ∀ n, ∀ x ∈ C, α n x = x)
    (alg : ∀ z : L, IsAlgebraic F z) (sub : ∀ z ∈ S, Bounded F α z)
    (h : x ∈ adjoin C S) : Bounded F α x := by
  induction h using IntermediateField.adjoin_induction with
  | mem z hz => exact sub z hz
  | algebraMap z => exact Bounded.fixed (fun n => eq n _ z.property) (alg _)
  | add _ _ _ _ a b => exact a.add b
  | mul _ _ _ _ a b => exact a.mul b
  | inv _ _ a => exact a.inv

#print axioms Bounded.add
#print axioms Bounded.mul
#print axioms Bounded.inv
#print axioms Bounded.fixed
#print axioms Bounded.inside
#print axioms Bounded.adjoined
end Wedge.Mixed
