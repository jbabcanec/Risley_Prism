import FormulaReduction

/-! Local constancy of a distinguished coordinate on a real analytic zero set. -/
noncomputable section
namespace Wedge.Local
open Set Filter Topology
open scoped BigOperators
set_option maxHeartbeats 2000000
set_option maxRecDepth 4000
variable {E : Type} [NormedAddCommGroup E] [NormedSpace ℝ E]
variable {p : E} {T : E → ℝ}


def Isolates (p : E) (T : E → ℝ) (f : E → ℝ) : Prop :=
  ∀ᶠ z in 𝓝 p, f z = 0 → (∀ᶠ w in 𝓝 z, f w = 0 → T w = T z) → T z = T p

namespace Vertical

def poly (a : ℕ → E → ℝ) (n : ℕ) (x : E) (z : ℝ) : ℝ :=
  ∑ i ∈ Finset.range n, a i x * z ^ i

def AtBase (p : E) (a : ℕ → E → ℝ) := ∀ i, AnalyticAt ℝ (a i) p

omit [NormedAddCommGroup E] [NormedSpace ℝ E] in
theorem shift (a : ℕ → E → ℝ) (m k : ℕ) (x : E) (z : ℝ) :
    ∑ i ∈ Finset.range (k + m), (if k ≤ i then a (i-k) x else 0) * z ^ i =
      z ^ k * poly a m x z := by
  rw [Finset.sum_range_add]
  have zero : ∑ i ∈ Finset.range k, (if k ≤ i then a (i-k) x else 0) * z ^ i = 0 := by
    apply Finset.sum_eq_zero
    intro i hi
    simp [not_le.mpr (Finset.mem_range.mp hi)]
  rw [zero,zero_add,poly,Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro i _
  rw [if_pos (Nat.le_add_right k i), Nat.add_sub_cancel_left, pow_add]
  ring

#print axioms Isolates
#print axioms shift
end Vertical
end Wedge.Local
