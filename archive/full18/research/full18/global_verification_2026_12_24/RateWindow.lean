import NativeTransport
import GraphPrior
import SpecNative

/-! The candidate prior after a change of sampling rate. The restrictions
on angles select one representative. We use a strict half-sampling window
for the finiteness statement, wider than the paper's sufficient interval. -/
noncomputable section
namespace Wedge.Candidates
open Wedge.Witness Wedge.AnalyticOptics Wedge.Sampling Wedge.Specialization
open Wedge.Readout.RealClock

def windowAt (s : ℝ) (x : Record.Parameters) : Prop :=
  ∀ j : Fin 11, if j.val < 3 then |x (turnIndex j)| < s / 2
    else if 6 ≤ j.val ∧ j.val < 9 then full (x (turnIndex j))
    else Record.Principal (x (turnIndex j))

theorem window_at {s : ℝ} (hs : 0 < s) {x : Record.Parameters}
    (w : windowAt s x) : window (scale (20 / s) x) := by
  intro i
  have a := w i
  by_cases e : i.val < 3
  · have hi : (turnIndex i).val < 3 := by
      simp only [turnIndex, dif_pos (show i.val < 9 by omega)]
      exact e
    rw [if_pos e] at a
    simp only [if_pos e,scale,if_pos hi]
    rw [abs_mul,abs_of_pos (show 0 < 20 / s by positivity),div_mul_eq_mul_div,
      div_lt_iff₀ hs]
    linarith
  · have hi : ¬ (turnIndex i).val < 3 := by
      unfold turnIndex
      split <;> simp only <;> omega
    simpa only [scale,if_neg hi, if_neg e] using a

theorem index_eq (s : ℝ) (x : Record.Parameters) (i : Fin 3) :
    ((Record.unpack (scale (20 / s) x)).rotor i).glass =
    ((Record.unpack x).rotor i).glass := by
  have hi : ¬ ((Fin.castLE (by decide : 3 ≤ 18) i) + 9).val < 3 := by
    revert i
    decide
  simp only [Record.unpack, scale, if_neg hi]

/-- All admissible alternative scanner vectors with the same first nine
spots. The strict forward model is tested at all seventeen ticks. -/
def fiber (s : ℝ) (m : ℕ) (x : Record.Parameters) : Set Record.Parameters :=
  {y ∈ Record.domain (Sampling.clock s 17) |
    indicesAtLeastOne y ∧ windowAt s y ∧
    Record.trace (Sampling.clock s m) x = Record.trace (Sampling.clock s m) y}

def refFiber (x : Record.Parameters) : Set Record.Parameters :=
  {y ∈ domain17 | indicesAtLeastOne y ∧
    Record.trace (Record.clock20 9) x = Record.trace (Record.clock20 9) y}

theorem finite_at_rate {s : ℝ} (hs : 0 < s) {x : Record.Parameters}
    (f : Set.Finite {y ∈ refFiber (scale (20 / s) x) | window y}) :
    Set.Finite (fiber s 9 x) := by
  have inj : Function.Injective (scale (20 / s)) := Function.LeftInverse.injective (undo hs)
  refine (f.preimage inj.injOn).subset ?_
  rintro y ⟨hy,one,w,same⟩
  refine ⟨⟨(domain_eq s y 17).mpr hy, ?_, ?_⟩,window_at hs w⟩
  · intro i
    rw [index_eq]
    exact one i
  · rwa [trace_eq,trace_eq]

theorem fewer_candidates {s : ℝ} (x : Record.Parameters) {m : ℕ} (h : 9 ≤ m) :
    fiber s m x ⊆ fiber s 9 x := by
  rintro y ⟨hy,one,w,same⟩
  refine ⟨hy,one,w,?_⟩
  funext i
  exact congrFun same (Fin.castLE h i)

#print axioms window_at
#print axioms index_eq
#print axioms finite_at_rate
#print axioms fewer_candidates
end Wedge.Candidates

