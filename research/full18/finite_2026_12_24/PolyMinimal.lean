import PolyLift

/-! Choose a polynomial of minimum degree at an ultrafilter of roots.
Its leading coefficient and vertical derivative are both nonzero there.
Every lower-degree relation has all coefficients zero at the ultrafilter. -/
noncomputable section
namespace Wedge.Local
open Set Filter Topology
open scoped BigOperators
set_option maxHeartbeats 2000000
set_option maxRecDepth 4000
variable {E : Type} [NormedAddCommGroup E] [NormedSpace ℝ E]
variable {p : E} {T : E → ℝ}


namespace Vertical

def Witness (p : E) (L : Ultrafilter (E × ℝ)) (d : ℕ) : Prop :=
  ∃ a, AtBase p a ∧ (∀ᶠ z in (L : Filter (E × ℝ)), a d z.1 ≠ 0) ∧
    ∀ᶠ z in (L : Filter (E × ℝ)), poly a (d+1) z.1 z.2 = 0

variable {L : Ultrafilter (E × ℝ)} {d : ℕ} {a : ℕ → E → ℝ}

theorem simple (min : ∀ i < d, ¬ Witness p L i) (ha : AtBase p a)
    (lead : ∀ᶠ z in (L : Filter (E × ℝ)), a d z.1 ≠ 0)
    (root : ∀ᶠ z in (L : Filter (E × ℝ)), poly a (d+1) z.1 z.2 = 0) :
    ∀ᶠ z in (L : Filter (E × ℝ)), poly (slope a) d z.1 z.2 ≠ 0 := by
  cases d with
  | zero =>
    obtain ⟨z,h,g⟩ := (lead.and root).exists
    exact False.elim (h (by simpa [poly] using g))
  | succ d =>
    apply Ultrafilter.eventually_not.mpr
    intro h
    apply min d (Nat.lt_succ_self d)
    refine ⟨slope a, ?_, ?_, h⟩
    · intro i
      exact (ha (i+1)).mul (show AnalyticAt ℝ (fun _ : E => ((i+1 : ℕ) : ℝ)) p from analyticAt_const)
    · filter_upwards [lead] with z hz
      exact mul_ne_zero hz (show ((d+1 : ℕ) : ℝ) ≠ 0 by positivity)

theorem vanished (min : ∀ i < d, ¬ Witness p L i) (ha : AtBase p a)
    {n : ℕ} (small : n ≤ d)
    (root : ∀ᶠ z in (L : Filter (E × ℝ)), poly a n z.1 z.2 = 0) :
    ∀ᶠ z in (L : Filter (E × ℝ)), ∀ i ∈ Finset.range n, a i z.1 = 0 := by
  induction n with
  | zero => simp
  | succ n ih =>
    have top : ∀ᶠ z in (L : Filter (E × ℝ)), a n z.1 = 0 := by
      by_contra h
      exact min n small ⟨a,ha,Ultrafilter.eventually_not.mpr h,root⟩
    have reduce : ∀ᶠ z in (L : Filter (E × ℝ)), poly a n z.1 z.2 = 0 := by
      filter_upwards [root,top] with z r t
      rw [poly,Finset.sum_range_succ,t,zero_mul,add_zero] at r
      exact r
    filter_upwards [top,ih (by omega) reduce] with z t h
    intro i hi
    rw [Finset.range_add_one,Finset.mem_insert] at hi
    rcases hi with rfl | hi
    · exact t
    · exact h _ hi

#print axioms simple
#print axioms vanished
end Vertical
end Wedge.Local
