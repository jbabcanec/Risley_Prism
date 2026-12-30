import FiniteCandidates

/-! A flat rotor permits every azimuth in a full turn without changing
any ray. An exact fiber containing it is infinite, even if the requested
record is longer than the seventeen exposures used for admissibility. -/
noncomputable section
namespace Wedge.Candidates
open Wedge.AnalyticOptics Wedge.Witness Wedge.Sampling

def phaseSlot (i : Fin 3) : Fin 18 :=
  Fin.castLE (by decide : 3 ≤ 18) i + 6

def setPhase (y : Record.Parameters) (i : Fin 3) (φ : ℝ) : Record.Parameters :=
  Function.update y (phaseSlot i) φ

variable {y x : Record.Parameters} {s : ℝ} {m : ℕ} {i : Fin 3}

private theorem unchanged_wedge (φ : ℝ) (j : Fin 3) :
    ((Record.unpack (setPhase y i φ)).rotor j).wedge =
    ((Record.unpack y).rotor j).wedge := by
  have neq : Fin.castLE (by decide : 3 ≤ 18) j + 3 ≠ phaseSlot i := by
    revert i j
    decide
  exact Function.update_of_ne neq _ _

private theorem unchanged_glass (φ : ℝ) (j : Fin 3) :
    ((Record.unpack (setPhase y i φ)).rotor j).glass =
    ((Record.unpack y).rotor j).glass := by
  have neq : Fin.castLE (by decide : 3 ≤ 18) j + 9 ≠ phaseSlot i := by
    revert i j
    decide
  exact Function.update_of_ne neq _ _

set_option maxHeartbeats 800000 in
theorem flat_snapshot (zero : ((Record.unpack y).rotor i).wedge = 0)
    (φ t : ℝ) :
    Record.snapshot (Record.unpack (setPhase y i φ)) t =
      Record.snapshot (Record.unpack y) t := by
  have faces (j : Fin 3) :
      Record.face ((Record.unpack (setPhase y i φ)).rotor j) t =
      Record.face ((Record.unpack y).rotor j) t := by
    by_cases e : j = i
    · subst j
      exact flat_any_rate _ _ ((unchanged_wedge φ i).trans zero) zero _
    · have speed : Fin.castLE (by decide : 3 ≤ 18) j ≠ phaseSlot i := by
        clear e zero
        revert i j
        decide
      have different : phaseSlot j ≠ phaseSlot i := by
        exact (by decide : ∀ a b : Fin 3, a ≠ b → phaseSlot a ≠ phaseSlot b) j i e
      have phase : ((Record.unpack (setPhase y i φ)).rotor j).phase =
          ((Record.unpack y).rotor j).phase :=
        Function.update_of_ne different _ _
      have rate : ((Record.unpack (setPhase y i φ)).rotor j).speed =
          ((Record.unpack y).rotor j).speed :=
        Function.update_of_ne speed _ _
      simp only [Record.face,Record.angle,unchanged_wedge,phase,rate]
  have d : 12 ≠ phaseSlot i := (by decide : ∀ k, 12 ≠ phaseSlot k) i
  have g : 13 ≠ phaseSlot i := (by decide : ∀ k, 13 ≠ phaseSlot k) i
  have u : 14 ≠ phaseSlot i := (by decide : ∀ k, 14 ≠ phaseSlot k) i
  have v : 15 ≠ phaseSlot i := (by decide : ∀ k, 15 ≠ phaseSlot k) i
  have p : 16 ≠ phaseSlot i := (by decide : ∀ k, 16 ≠ phaseSlot k) i
  have q : 17 ≠ phaseSlot i := (by decide : ∀ k, 17 ≠ phaseSlot k) i
  simp only [Record.snapshot,faces,unchanged_glass]
  simp only [Record.entry,Record.momentum,Record.lengthSq,Record.slope,
    Record.unpack,setPhase,Function.update_of_ne d,Function.update_of_ne g,
    Function.update_of_ne u,Function.update_of_ne v,Function.update_of_ne p,
    Function.update_of_ne q]

theorem flat_phase_fiber (h : y ∈ fiber s m x)
    (zero : ((Record.unpack y).rotor i).wedge = 0)
    {φ : ℝ} (hp : Wedge.Readout.RealClock.full φ) :
    setPhase y i φ ∈ fiber s m x := by
  obtain ⟨hy,one,w,same⟩ := h
  have u : 14 ≠ phaseSlot i := (by decide : ∀ k, 14 ≠ phaseSlot k) i
  have v : 15 ≠ phaseSlot i := (by decide : ∀ k, 15 ≠ phaseSlot k) i
  refine ⟨⟨⟨?_,?_,?_⟩,?_⟩,?_,?_,?_⟩
  · intro j
    rw [unchanged_wedge]
    exact hy.chart.wedge j
  · simpa only [Record.unpack,setPhase,Function.update_of_ne u] using hy.chart.ax
  · simpa only [Record.unpack,setPhase,Function.update_of_ne v] using hy.chart.ay
  · intro j
    rw [flat_snapshot zero]
    exact hy.strict j
  · intro j
    rw [unchanged_glass]
    exact one j
  · intro j
    by_cases eq : turnIndex j = phaseSlot i
    · have a := (by decide : ∀ k : Fin 11, ∀ l : Fin 3, turnIndex k = phaseSlot l →
        ¬ k.val < 3 ∧ (6 ≤ k.val ∧ k.val < 9)) j i eq
      simpa only [if_neg a.1,if_pos a.2,setPhase,eq,Function.update_self] using hp
    · simpa only [setPhase,Function.update_of_ne eq] using w j
  · rw [same]
    funext j
    simp only [Record.trace,Record.observations,flat_snapshot zero]

theorem flat_infinite (h : y ∈ fiber s m x)
    (zero : ((Record.unpack y).rotor i).wedge = 0) :
    Set.Infinite (fiber s m x) := by
  intro fin
  have proj := fin.image (fun z => z (phaseSlot i))
  apply Set.Ioo_infinite (by positivity : (0 : ℝ) < 2 * Real.pi)
  apply proj.subset
  intro φ hp
  exact ⟨setPhase y i φ,flat_phase_fiber h zero ⟨hp.1.le,hp.2⟩,Function.update_self _ _ _⟩

theorem generic_nonzero_wedges (s : ℝ) (hs : 0 < s) :
    ∃ G : Set Record.Parameters, IsOpen G ∧ G ⊆ allowedAt s ∧
      allowedAt s ⊆ closure G ∧
        ∀ x ∈ G, ∀ m : ℕ, 9 ≤ m → Set.Finite (fiber s m x) ∧
          ∀ y ∈ fiber s m x, ∀ i : Fin 3, ((Record.unpack y).rotor i).wedge ≠ 0 := by
  obtain ⟨G,op,sub,dense,finite⟩ := generic_finite_candidates s hs
  refine ⟨G,op,sub,dense,?_⟩
  intro x hx m hm
  have f := finite x hx m hm
  exact ⟨f,fun _ h _ zero => flat_infinite h zero f⟩

#print axioms flat_snapshot
#print axioms flat_phase_fiber
#print axioms flat_infinite
#print axioms generic_nonzero_wedges
end Wedge.Candidates
end
