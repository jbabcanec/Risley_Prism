import TheoremOne
import TimesTameFinal
import FormulaReduction

/-! The sharp sample count is independent of the finite-exception
strengthening. Only the last theorem takes an additional argument. -/
noncomputable section
namespace Wedge.Publication
open Set Filter Topology Wedge.Specialization Wedge.Witness Wedge.Graph
open Wedge.Readout Wedge.Identification Wedge.Flow Wedge.Dimension
open Wedge.AnalyticOptics Wedge.AnalyticOptics.Record Wedge.Candidates
open Wedge.Sampling Wedge.Tenth
set_option maxHeartbeats 3000000
set_option maxRecDepth 5000
open Wedge.Fold Wedge.Fold.Physical Wedge.Arbitrary

open Wedge.Tame

def Good (B : ℝ) (τ : Times) (t : ℝ) : Prop :=
  identifies B (tenth τ t) ∧
  dimH (trace (tenth τ t) '' scanSet B τ t) = 18 ∧
  dimH (duplicateTen B τ t) ≤ 17 ∧ dimH (ambiguousTen B τ t) ≤ 17

def NineResult (B : ℝ) (τ : Times) : Prop :=
  (∃ G : Set Parameters, IsOpen G ∧ G ⊆ openNine τ ∧ openNine τ ⊆ closure G ∧
      ∀ x ∈ G, ∃ U : Set Parameters, IsOpen U ∧ x ∈ U ∧ U ⊆ domain τ ∧
        InjOn (trace τ) U) ∧ RegularMultiple τ (box B)

theorem sharp {B : ℝ} (hB : 0 < B) {τ : Times} (d : Function.Injective τ) :
    IsLeast {m : ℕ | ∃ σ : Fin m → ℝ, identifies B σ} 10 ∧
    NineResult B τ ∧
    ∃ T : Set ℝ, T.Countable ∧ ∀ t ∉ T, ∀ b > 0, Good b τ t := by
  have p := nine_positions hB d
  exact ⟨minimum hB,⟨p.1,p.2.1⟩,ten_countable d⟩

theorem inside_interval {τ : Times} (d : Function.Injective τ)
    {a b : ℝ} (h : a < b) :
    ∃ t ∈ Ioo a b, t ∉ Set.range τ ∧ ∀ B > 0, Good B τ t := by
  obtain ⟨T,ct,good⟩ := ten_countable d
  have c := ct.union (Set.finite_range τ).countable
  have fail : ¬ Ioo a b ⊆ T ∪ Set.range τ := by
    intro sub
    have single (x : ℝ) : IsMeagre ({x} : Set ℝ) := by
      apply small_closed isClosed_singleton
      apply Set.eq_empty_of_forall_notMem
      intro y hy
      have e : y = x := Set.mem_singleton_iff.mp (show y ∈ ({x} : Set ℝ) from interior_subset hy)
      subst y
      have mem : ∀ᶠ z in 𝓝[>] x, z ∈ ({x} : Set ℝ) :=
        mem_nhdsWithin_of_mem_nhds (mem_interior_iff_mem_nhds.mp hy)
      obtain ⟨z,hz,gt⟩ := (mem.and self_mem_nhdsWithin).exists
      exact (show x < z from gt).ne (show z = x from hz).symm
    have small := isMeagre_biUnion c (fun z _ => single z)
    have m : IsMeagre (Ioo a b) :=
      small.mono (fun z hz => mem_iUnion₂.mpr ⟨z,sub hz,rfl⟩)
    exact (Set.nonempty_Ioo.mpr h).ne_empty (isOpen_Ioo.interior_eq.symm.trans (no_open m))
  obtain ⟨t,mem,ne⟩ := Set.not_subset.mp fail
  exact ⟨t,mem,fun w => ne (Or.inr w),good t (fun w => ne (Or.inl w))⟩

/-- The manuscript's stronger conclusion for bounded intervals,
conditional on analytic parametrization of bounded sign conditions. -/
theorem finite_version (cells : Formula.BoundedParametrization)
    {B : ℝ} (hB : 0 < B) {τ : Times} (d : Function.Injective τ) (a b : ℝ) :
    IsLeast {m : ℕ | ∃ σ : Fin m → ℝ, identifies B σ} 10 ∧
    NineResult B τ ∧
    ∃ T : Set ℝ, T.Finite ∧ T ⊆ Icc a b ∧
      ∀ t ∈ Icc a b, t ∉ T → Good B τ t := by
  obtain ⟨least,local_result,_⟩ := sharp hB d
  exact ⟨least,local_result,ten_finite d hB
    (cells _ (Formula.incidence_bounded B a b τ) (Formula.incidence_test B a b τ))⟩

#print axioms sharp
#print axioms inside_interval
#print axioms finite_version
end Wedge.Publication
