import Ranks
import ColumnRates
import Mathlib.Tactic.NormNum

/-!
Evaluate the independently derived scanner derivative on the exact
witness. The test compares all coordinate entries, including tick
weights, to the formulas used in the integer certificates.
-/
namespace Wedge.Witness
open Wedge.Minor Wedge.GermJet Wedge.GermJet.Column Wedge.Jet
set_option maxRecDepth 10000
set_option maxHeartbeats 3000000

def delta (j i : ℕ) : ℚ := if j = i then 1 else 0
def rotor (k i : ℕ) : Vec ℚ := ((cosK k i).value, (sinK k i).value)
def motion (k i j : ℕ) : Vec ℚ :=
  let a := rotor k i
  add (scale (delta j (4+i)) a) (scale (delta j (7+i)) (-a.2,a.1))

/-- Directions are source, compensated beam, the two rotated amplitude
directions of each rotor and the five hardware directions in that order. -/
def baseRate (k j : ℕ) : Vec ℚ :=
  response (4/3) (7/5) (3/2) 6 100
    (delta j 10) (delta j 11) (delta j 12) (delta j 13) (delta j 14)
    (1,0) (rotor k 0) (rotor k 1) (rotor k 2)
    (delta j 2,delta j 3) (delta j 0,delta j 1)
    (motion k 0 j) (motion k 1 j) (motion k 2 j)

def source (n j : ℕ) := if n = 18 ∧ 15 ≤ j then j+7 else j
def indexU (m : ℕ) := if m < 15 then m else if m < 30 then m-15 else m-30+7
def weight (k m : ℕ) : ℚ := if m < 15 then 1 else if m < 30 then k else (k:ℚ)*k
def axis (i : ℕ) : Bool := i % 2 == 1

def computed (n i j : ℕ) : ℚ :=
  let m := source n j
  let pair := baseRate (i/2) (indexU m)
  weight (i/2) m * (if axis i then pair.2 else pair.1)

def compareRow (n i : ℕ) : Bool :=
  (List.range n).all fun j => decide (computed n i j = (entry n i j).value)

theorem compare33 : (List.range 33).all (compareRow 33) = true := by decide +kernel
theorem compare18 : (List.range 18).all (compareRow 18) = true := by decide +kernel

theorem compareEntry {n : ℕ} (ok : (List.range n).all (compareRow n) = true)
    (i j : Fin n) : computed n i j = (entry n i j).value := by
  have row := List.all_eq_true.mp ok _ (List.mem_range.mpr i.isLt)
  unfold compareRow at row
  exact of_decide_eq_true (List.all_eq_true.mp row _ (List.mem_range.mpr j.isLt))

#print axioms compare33
#print axioms compare18
#print axioms compareEntry
end Wedge.Witness
