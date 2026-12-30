import LowerSard
import FoldNative

/-! Regular fibers of the nine-position map. A nonempty open set of
ambiguous records contains a record on which every transmitting
realization is regular. Index restrictions can be imposed on the two
witnesses independently. -/
open Set
noncomputable section
namespace Wedge.Fold
open Wedge.AnalyticOptics Wedge.AnalyticOptics.Record
set_option maxHeartbeats 1800000

def coord : Nine ≃L[ℝ] Parameters := ContinuousLinearEquiv.ofFinrankEq (by
  simp [Nine,Plane,Parameters,Module.finrank_pi_fintype,Module.finrank_prod])

def flattened (time : Fin 9 → ℝ) := coord ∘ Record.trace time

variable {time : Fin 9 → ℝ} {A : Set Parameters}

theorem flatAnalytic (time : Fin 9 → ℝ) :
    AnalyticOnNhd ℝ (flattened time) (domain time) := by
  intro x hx
  exact (coord.toContinuousLinearMap.analyticAt _).comp ((finiteChart time).2 x hx)

theorem flat_regular {x : Parameters} (hx : x ∈ domain time) :
    Function.Injective (fderiv ℝ (flattened time) x) ↔
      Function.Injective (fderiv ℝ (Record.trace time) x) := by
  have h := (coord.toContinuousLinearMap.hasFDerivAt.comp x
    ((finiteChart time).2 x hx).differentiableAt.hasFDerivAt).fderiv
  change fderiv ℝ (flattened time) x =
    coord.toContinuousLinearMap.comp (fderiv ℝ (Record.trace time) x) at h
  rw [h]
  exact ⟨fun inj _ _ e => inj (congrArg coord e),coord.injective.comp⟩

theorem trace_critical_empty (time : Fin 9 → ℝ) :
    interior (Record.trace time '' {x ∈ domain time |
      ¬ Function.Injective (fderiv ℝ (Record.trace time) x)}) = ∅ := by
  let U := Record.trace time '' {x ∈ domain time |
      ¬ Function.Injective (fderiv ℝ (Record.trace time) x)}
  have sub : coord '' interior U ⊆ flattened time '' {x ∈ domain time |
      ¬ Function.Injective (fderiv ℝ (flattened time) x)} := by
    rintro z ⟨u,hu,rfl⟩
    obtain ⟨x,⟨hx,bad⟩,rfl⟩ := interior_subset (s := U) hu
    exact ⟨x,⟨hx,fun r => bad ((flat_regular hx).mp r)⟩,rfl⟩
  have e := interior_maximal sub (coord.isOpenMap _ isOpen_interior)
  rw [critical_empty (flatAnalytic time) (finiteChart time).1] at e
  exact eq_empty_iff_forall_notMem.mpr fun z hz => e (mem_image_of_mem coord hz)

theorem from_ambiguity (h : Multiple time A) :
    ∃ x ∈ A ∩ domain time, ∃ y ∈ A ∩ domain time,
      x ≠ y ∧ Record.trace time x = Record.trace time y ∧
      Function.Injective (fderiv ℝ (Record.trace time) x) ∧
      Function.Injective (fderiv ℝ (Record.trace time) y) := by
  obtain ⟨U,ou,nu,m⟩ := h
  let V := Record.trace time '' {x ∈ domain time |
      ¬ Function.Injective (fderiv ℝ (Record.trace time) x)}
  have ns : ¬ U ⊆ V := by
    intro s
    have e := interior_maximal s ou
    rw [show interior V = ∅ from trace_critical_empty time] at e
    exact nu.ne_empty (eq_empty_of_subset_empty e)
  obtain ⟨z,hz,r⟩ := not_subset.mp ns
  obtain ⟨x,hx,y,hy,ne,ex,ey⟩ := m z hz
  refine ⟨x,hx,y,hy,ne,ex.trans ey.symm,?_,?_⟩
  · exact Classical.byContradiction fun bad => r ⟨x,⟨hx.2,bad⟩,ex⟩
  · exact Classical.byContradiction fun bad => r ⟨y,⟨hy.2,bad⟩,ey⟩

#print axioms flat_regular
#print axioms trace_critical_empty
#print axioms from_ambiguity
end Wedge.Fold
