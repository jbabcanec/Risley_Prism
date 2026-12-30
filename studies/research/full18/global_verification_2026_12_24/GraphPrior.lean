import WitnessTheorem
import RealReadout
import Mathlib.Tactic.FinCases

/-! The angular chart is unwrapped here. Finiteness of individual graph
coordinates then implies finiteness of physical parameter vectors. Only
window restrictions are used. No assumptions about distinct speeds,
lower bounds on wedge size or equality of indices enter this step. -/
noncomputable section
namespace Wedge.Candidates
open Wedge.AnalyticOptics Wedge.Witness Wedge.Readout.RealClock
open Real

/-- Turns 0–2 denote speeds, 3–5 wedges, 6–8 azimuths and 9–10 launch
angles. The speed window is wider than Table 2 on the reference clock.
All non-azimuth angles use the principal interval. -/
def window (x : Record.Parameters) : Prop :=
  ∀ j : Fin 11, if j.val < 3 then |x (turnIndex j)| < 10
    else if 6 ≤ j.val ∧ j.val < 9 then full (x (turnIndex j))
    else Record.Principal (x (turnIndex j))

theorem circle_eq {x y : Record.Parameters}
    (same : physicalGraph x = physicalGraph y) (j : Fin 11) :
    circle (turnAngle j x) = circle (turnAngle j y) := by
  have h₁ : ((cos (turnAngle j x) : ℝ) : ℂ) = ((cos (turnAngle j y) : ℝ) : ℂ) :=
    congrFun same (.turn j false)
  have h₂ : ((sin (turnAngle j x) : ℝ) : ℂ) = ((sin (turnAngle j y) : ℝ) : ℂ) :=
    congrFun same (.turn j true)
  exact Prod.ext (Complex.ofReal_injective h₁) (Complex.ofReal_injective h₂)

theorem angle_eq {x y : Record.Parameters} (wx : window x) (wy : window y)
    (same : physicalGraph x = physicalGraph y) (j : Fin 11) :
    x (turnIndex j) = y (turnIndex j) := by
  have e := circle_eq same j
  have a := wx j
  have b := wy j
  by_cases first : j.val < 3
  · simp only [if_pos first] at a b
    have cc : Wedge.Readout.RealClock.clock (x (turnIndex j)) =
        Wedge.Readout.RealClock.clock (y (turnIndex j)) := by
      simp only [turnAngle, if_pos first] at e
      simpa only [Wedge.Readout.RealClock.clock, stepAngle, div_mul_eq_mul_div] using e
    obtain ⟨ax,bx⟩ := abs_lt.mp a
    obtain ⟨ay,by'⟩ := abs_lt.mp b
    apply clockWindow _ _ cc <;> linarith
  simp only [if_neg first] at a b
  simp only [turnAngle, if_neg first, one_mul] at e
  by_cases az : 6 ≤ j.val ∧ j.val < 9
  · rw [if_pos az] at a b
    exact fullInjective a b e
  rw [if_neg az] at a b
  apply circleInjective _ _ e
  · linarith only [a.1,b.2,Real.pi_pos]
  · linarith only [a.2,b.1,Real.pi_pos]

theorem graph_injective : Set.InjOn physicalGraph {x | window x} := by
  intro x wx y wy same
  have ang := angle_eq wx wy same
  have lin (j : Fin 7) : x (linearIndex j) = y (linearIndex j) :=
    Complex.ofReal_injective (congrFun same (.linear j))
  have cover : ∀ i : Fin 18, (∃ j, turnIndex j = i) ∨ (∃ j, linearIndex j = i) := by
    decide
  funext i
  rcases cover i with ⟨j,rfl⟩ | ⟨j,rfl⟩
  · exact ang j
  · exact lin j

theorem finite_native {S : Set Record.Parameters}
    (h : ∀ i : Slot, Set.Finite ((fun x => physicalGraph x i) '' S)) :
    Set.Finite {x ∈ S | window x} := by
  classical
  let : Finite Slot := by
    let f : ((Fin 11 × Bool) ⊕ Fin 7 ⊕ Fin 34) → Slot :=
      Sum.elim (fun b => .turn b.1 b.2) (Sum.elim Slot.linear Slot.spot)
    apply Finite.of_surjective f
    intro x
    cases x with
    | turn i b => exact ⟨.inl (i,b),rfl⟩
    | linear j => exact ⟨.inr (.inl j),rfl⟩
    | spot j => exact ⟨.inr (.inr j),rfl⟩
  let T (i : Slot) := (fun x => physicalGraph x i) '' S
  let tf : ∀ i, Finite (T i) := fun i => (h i).to_subtype
  let f : {x // x ∈ S ∧ window x} → (∀ i, T i) :=
    fun x i => ⟨physicalGraph x.val i, x.val,x.property.1,rfl⟩
  have hf : Function.Injective f := by
    intro x y e
    apply Subtype.ext
    apply graph_injective x.property.2 y.property.2
    funext i
    exact congrArg Subtype.val (congrFun e i)
  exact Finite.of_injective f hf

#print axioms circle_eq
#print axioms angle_eq
#print axioms graph_injective
#print axioms finite_native
end Wedge.Candidates

