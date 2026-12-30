import InteriorPath
import Mathlib.Tactic.FinCases

noncomputable section
open Real Filter Topology Set
namespace Wedge.Fold.Physical
open Wedge.AnalyticOptics Wedge.Witness
set_option maxHeartbeats 1500000

def prior (B : ℝ) : Set Record.Parameters := {x |
  (∀ i, 0 < ((Record.unpack x).rotor i).speed ∧ ((Record.unpack x).rotor i).speed < B) ∧
  ((Record.unpack x).rotor 0).speed < ((Record.unpack x).rotor 1).speed ∧
  ((Record.unpack x).rotor 1).speed < ((Record.unpack x).rotor 2).speed ∧
  (∀ i, 0 < ((Record.unpack x).rotor i).wedge ∧ ((Record.unpack x).rotor i).wedge < π/10) ∧
  (∀ i, 0 < ((Record.unpack x).rotor i).phase ∧ ((Record.unpack x).rotor i).phase < π/10) ∧
  (∀ i, 13/10 < ((Record.unpack x).rotor i).glass ∧ ((Record.unpack x).rotor i).glass < 31/20) ∧
  (50 < x 12 ∧ x 12 < 200) ∧ (2 < x 13 ∧ x 13 < 15) ∧
  (-(π/90) < x 14 ∧ x 14 < π/90) ∧ (-(π/90) < x 15 ∧ x 15 < π/90) ∧
  (-5 < x 16 ∧ x 16 < 5) ∧ (-5 < x 17 ∧ x 17 < 5)}

theorem prior_open (B : ℝ) : IsOpen (prior B) := by
  unfold prior Record.unpack
  simp only [Set.ofPred_and,Set.ofPred_forall]
  repeat' first
    | apply IsOpen.inter
    | apply isOpen_iInter_of_finite; intro i
    | exact isOpen_lt (by fun_prop) (by fun_prop)

theorem prior_common {B : ℝ} (hB : B ≤ 7/2)
    {x : Record.Parameters} (hx : x ∈ prior B) : Interior (Record.unpack x) := by
  obtain ⟨s,_,_,w,p,n,d,g,b,c,m,k⟩ := hx
  refine ⟨fun i => ⟨?_,(s i).2.trans_le hB⟩,w,fun i => ⟨?_,(p i).2⟩,n,d,g,b,c,m,k⟩
  · exact lt_trans (by norm_num) (s i).1
  · exact lt_trans (neg_neg_of_pos (by positivity)) (p i).1

def relaxed (B : ℝ) : Set Record.Parameters := {x |
  (∀ i, ((Record.unpack x).rotor i).speed < B) ∧
  (∀ i, ((Record.unpack x).rotor i).wedge < π/10) ∧
  (∀ i, 0 < ((Record.unpack x).rotor i).phase ∧ ((Record.unpack x).rotor i).phase < π/10) ∧
  (∀ i, 13/10 < ((Record.unpack x).rotor i).glass ∧ ((Record.unpack x).rotor i).glass < 31/20) ∧
  (50 < x 12 ∧ x 12 < 200) ∧ (2 < x 13 ∧ x 13 < 15) ∧
  (-(π/90) < x 14 ∧ x 14 < π/90) ∧ (-(π/90) < x 15 ∧ x 15 < π/90) ∧
  (-5 < x 16 ∧ x 16 < 5) ∧ (-5 < x 17 ∧ x 17 < 5)}

theorem relaxed_open (B : ℝ) : IsOpen (relaxed B) := by
  unfold relaxed Record.unpack
  simp only [Set.ofPred_and,Set.ofPred_forall]
  repeat' first
    | apply IsOpen.inter
    | apply isOpen_iInter_of_finite; intro i
    | exact isOpen_lt (by fun_prop) (by fun_prop)

#print axioms relaxed_open
#print axioms prior_open
#print axioms prior_common
end Wedge.Fold.Physical
