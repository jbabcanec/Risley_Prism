import NineNative
import ActiveGlass

/-! Inactivity would contradict finiteness, using only the nine
measurement times. The phase perturbation is the argument in
ActiveGlass with the nine-exposure open domain. -/
noncomputable section
namespace Wedge.Nine
open Wedge.AnalyticOptics Wedge.Witness Wedge.Sampling Wedge.Terminal
open Wedge.Candidates (phaseSlot setPhase flat_snapshot transparent_snapshot)
open Filter Topology
set_option maxHeartbeats 1600000
variable {y x : Record.Parameters} {s : ℝ} {i : Fin 3}

theorem inactive_infinite (h : y ∈ solutions s x)
    (inactive : ((Record.unpack y).rotor i).wedge = 0 ∨ ((Record.unpack y).rotor i).glass = 1) :
    Set.Infinite (solutions s x) := by
  intro fin
  obtain ⟨hy,idx,w,same⟩ := h
  let p := y (phaseSlot i)
  have hp : Wedge.Readout.RealClock.full p := by
    have h := w (⟨i.val+6,by omega⟩ : Fin 11)
    have e : turnIndex (⟨i.val+6,by omega⟩ : Fin 11) = phaseSlot i := by
      fin_cases i <;> rfl
    simp only [e,if_neg (by omega : ¬ i.val + 6 < 3),
      if_pos (by omega : 6 ≤ i.val+6 ∧ i.val+6 < 9)] at h
    exact h
  have ct : Continuous (setPhase y i) := by
    apply continuous_pi
    intro j
    by_cases e : j = phaseSlot i
    · subst j
      simp only [setPhase,Function.update_self]
      exact continuous_id
    · simp only [setPhase,Function.update_of_ne e]
      exact continuous_const
  have e : setPhase y i p = y := by simp [p,setPhase]
  have good : ∀ᶠ t in 𝓝 p, setPhase y i t ∈ Record.domain (Sampling.clock s 9) :=
    ct.continuousAt.eventually ((Record.finiteChart _).1.eventually_mem (by rwa [e]))
  obtain ⟨ε,pos,sub⟩ := Metric.mem_nhds_iff.mp good
  apply Set.Ioo_infinite (show p < min (p+ε) (2*Real.pi) from
    lt_min (lt_add_of_pos_right _ pos) hp.2)
  apply (fin.image (fun z => z (phaseSlot i))).subset
  intro φ ht
  have lt := lt_min_iff.mp ht.2
  have full : Wedge.Readout.RealClock.full φ := ⟨hp.1.trans ht.1.le,lt.2⟩
  have hy' : setPhase y i φ ∈ Record.domain (Sampling.clock s 9) := by
    apply sub
    rw [Metric.mem_ball,Real.dist_eq,abs_of_pos (sub_pos.mpr ht.1)]
    linarith only [lt.1]
  refine ⟨setPhase y i φ,⟨hy',?_,?_,?_⟩,Function.update_self _ _ _⟩
  · intro j
    have ne : Fin.castLE (by decide : 3 ≤ 18) j + 9 ≠ phaseSlot i := by
      fin_cases i <;> fin_cases j <;> decide
    simpa only [Record.unpack,setPhase,Function.update_of_ne ne] using idx j
  · intro j
    by_cases eq : turnIndex j = phaseSlot i
    · have a := (by decide : ∀ k : Fin 11, ∀ l : Fin 3, turnIndex k = phaseSlot l →
        ¬ k.val < 3 ∧ (6 ≤ k.val ∧ k.val < 9)) j i eq
      simpa only [if_neg a.1,if_pos a.2,setPhase,eq,Function.update_self] using full
    · simpa only [setPhase,Function.update_of_ne eq] using w j
  · rw [same]
    funext j
    rcases inactive with flat|one
    · simp only [Record.trace,Record.observations,flat_snapshot flat]
    · exact (transparent_snapshot one φ _ (hy'.strict j) (hy.strict j)).symm

theorem all_active (h : Set.Finite (solutions s x)) (hy : y ∈ solutions s x) (j : Fin 3) :
    ((Record.unpack y).rotor j).wedge ≠ 0 ∧ 1 < ((Record.unpack y).rotor j).glass := by
  refine ⟨fun zero => inactive_infinite (i:=j) hy (Or.inl zero) h,lt_of_le_of_ne (hy.2.1 j) ?_⟩
  exact fun one => inactive_infinite (i:=j) hy (Or.inr one.symm) h

#print axioms inactive_infinite
#print axioms all_active
end Wedge.Nine
