import IsolatedTimes

/-! Eliminate uncountably many exceptional times by using a countable
dense set of scanners, each having only countably many coincidence times.
A single scanner in the interior of an exceptional set detects that time. -/
noncomputable section
namespace Wedge.Tenth
open Set TopologicalSpace Filter Topology
open Wedge.AnalyticOptics Wedge.AnalyticOptics.Record Wedge.Sampling
open Wedge.GlobalReduction Wedge.Flow
set_option maxHeartbeats 2400000

theorem fewTimes (proof17 : GenericIdentification) (τ : Fin 9 → ℝ)
    (nine : IsMeagre {x | ¬ (rivals unrestricted τ x).Countable}) :
    (failures unrestricted τ).Countable := by
  let N (m : ℕ) := {n : ℕ // 0 < (n:ℝ) ∧ 6*(m:ℝ) < n}
  let D (m : ℕ) := ⋃ q : ℚ, ⋃ n : N m, gridExceptions (bounded m) q n.val
  have thin (m : ℕ) : IsMeagre (D m) :=
    isMeagre_iUnion fun _ => isMeagre_iUnion fun n =>
      transferGrid proof17 (fun _ h => h) (bounded_phases m)
        (gridGuide (bounded_rates m) n.val n.property.1 n.property.2)
  have good : Dense {x | (rivals unrestricted τ x).Countable ∧ x ∉ ⋃ m, D m} := by
    apply (dense_of_mem_residual (nine.union (isMeagre_iUnion thin))).mono
    intro x hx
    exact ⟨Classical.byContradiction (fun e => hx (Or.inl e)),fun h => hx (Or.inr h)⟩
  obtain ⟨B,sub,ct,dense⟩ := good.exists_countable_dense_subset
  let times (x : Parameters) := ⋃ y ∈ rivals unrestricted τ x, matchAt x y
  have small (x : Parameters) (hx : x ∈ B) : (times x).Countable := by
    obtain ⟨cx,avoid⟩ := sub hx
    apply cx.biUnion
    intro y hy
    apply countable_matches
    by_contra nonempty
    obtain ⟨m,bx,by'⟩ := together hy.1 hy.2.1
    obtain ⟨q,n,pos,sn,incl⟩ := embedGrid (6*(m:ℝ)) isOpen_interior
      (nonempty_iff_ne_empty.mpr nonempty)
    apply avoid
    refine mem_iUnion.mpr ⟨m,mem_iUnion.mpr ⟨q,mem_iUnion.mpr ⟨⟨n,pos,sn⟩,?_⟩⟩⟩
    apply gridSubset (bounded m) τ q n
    exact ⟨y,⟨bx,by',hy.2.2⟩,fun k => interior_subset (incl k)⟩
  have count : (⋃ x ∈ B, times x).Countable := ct.biUnion small
  apply count.mono
  intro t ht
  obtain ⟨x,hx,h⟩ := dense.exists_mem_open isOpen_interior
    (show (interior (exceptions unrestricted τ t)).Nonempty from ht)
  obtain ⟨y,hy,same⟩ := interior_subset h
  exact mem_iUnion₂.mpr ⟨x,hx,mem_iUnion₂.mpr ⟨y,hy,same⟩⟩

theorem countable_exceptions (solve : Alignment) {s : ℝ} (hs : 0 < s) :
    ∃ T : Set ℝ, T.Countable ∧ ∀ t ∉ T,
      ∃ E : Set Parameters, IsMeagre E ∧
        ∀ x ∈ unrestricted, x ∉ E → x ∈ domain (clock s 9) → valid x t →
        ∀ y ∈ unrestricted, y ∈ domain (clock s 9) → valid y t →
        trace (clock s 9) x = trace (clock s 9) y → posn x t = posn y t → x = y := by
  refine ⟨_,fewTimes (from_axis_problem solve) _ (countableRivals hs),?_⟩
  intro t ht
  rw [failures_eq locally_unrestricted] at ht
  have small : IsMeagre (exceptions unrestricted (clock s 9) t) :=
    Classical.byContradiction ht
  refine ⟨_,small,?_⟩
  intro x hx ok dx vx y hy dy vy e v
  by_contra ne
  exact ok ⟨y,⟨hx,hy,ne,dx,dy,e⟩,vx,vy,v⟩

#print axioms fewTimes
#print axioms countable_exceptions
end Wedge.Tenth
